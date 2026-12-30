"""ISO-pHNN submission: a port-Hamiltonian neural network fitted to state derivatives.

Upload it in the app together with examples/iso-phnn/hparams.yaml, and choose the
input-state-output track: the method learns from measured states, so it does not run on
the input-output track.

Summary:
    Model:    dx/dt = (J(x) - R(x)) grad H(x) + G(x) u,  y = G(x)^T grad H(x)
    Learns:   J, R, H and G as networks or simpler forms, chosen in the hyperparameters (G can be given)
    Data:     all samples; derivatives by finite differences of the states
    Loss:     error of the derivatives, plus output_weight times the error of the outputs
    Training: AdamW with a warm-up and a cosine learning rate

J is skew-symmetric and R positive semidefinite.

Ported from the original ISO-pHNN code. Differences:
    - The input is held constant over a step, because the platform calls model(x, u).
      The original interpolates it between samples.
    - normalized_mse is a reconstruction: the original definition was not available.
    - G_known (added for the comparison) fixes the input matrix instead of learning it.
    - The "spring" J is left out, and H is corrected for the "linear" grad_H.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


HPARAMS = {
    "seed",
    "normalize_x", "normalize_u", "normalize_y", "normalize_xdot",
    "hidden_dim", "depth", "J", "R", "grad_H", "G",
    "epochs", "batch_size", "learning_rate", "warmup_fraction", "weight_decay",
    "loss_fn", "output_weight", "log_every", "G_known",
}
TEXT_HPARAMS = {"J", "R", "grad_H", "G", "loss_fn"}

# Samples lost at each end of a trajectory by the seven-point derivative.
EDGE = 3


# ==========================================================================================
# NETWORKS
# ==========================================================================================

class MLP(nn.Sequential):
    """`depth` hidden layers with LayerNorm and SiLU."""

    def __init__(self, input_dim, hidden_dim, output_dim, depth):
        dims = [input_dim] + [hidden_dim] * depth
        super().__init__(
            *(nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU(inplace=True))
              for a, b in zip(dims, dims[1:])),
            nn.Linear(hidden_dim, output_dim),
        )


class KANLinear(nn.Module):
    """A KAN layer, from https://github.com/Blealtan/efficient-kan (without grid updates)."""

    def __init__(self, in_features, out_features, grid_size=4, spline_order=3, scale_noise=0.1):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.spline_order = spline_order
        h = 2 / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1) * h - 1
        self.register_buffer("grid", grid.expand(in_features, -1).contiguous())

        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.empty(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))

        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
        with torch.no_grad():
            noise = (torch.rand(grid_size + 1, in_features, out_features) - 1 / 2)
            noise = noise * scale_noise / grid_size
            points = self.grid.T[spline_order:-spline_order]
            self.spline_weight.copy_(self.curve2coeff(points, noise))
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))

    def b_splines(self, x):
        """B-spline bases at x: (batch, in_features, grid_size + spline_order)."""
        grid, x = self.grid, x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left = (x - grid[:, :-(k + 1)]) / (grid[:, k:-1] - grid[:, :-(k + 1)])
            right = (grid[:, k + 1:] - x) / (grid[:, k + 1:] - grid[:, 1:-k])
            bases = left * bases[:, :, :-1] + right * bases[:, :, 1:]
        return bases.contiguous()

    def curve2coeff(self, x, y):
        """Spline coefficients that interpolate y (batch, in, out) at x (batch, in)."""
        solution = torch.linalg.lstsq(self.b_splines(x).transpose(0, 1), y.transpose(0, 1)).solution
        return solution.permute(2, 0, 1)

    def forward(self, x):
        spline_weight = self.spline_weight * self.spline_scaler.unsqueeze(-1)
        return (F.linear(F.silu(x), self.base_weight)
                + F.linear(self.b_splines(x).flatten(1), spline_weight.flatten(1)))


class KAN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, depth):
        super().__init__()
        dims = [input_dim] + [hidden_dim] * depth + [output_dim]
        self.layers = nn.ModuleList(KANLinear(a, b) for a, b in zip(dims, dims[1:]))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


# ==========================================================================================
# PARAMETRIZATIONS OF J, R, grad H AND G
# J and R modules return the matrix at every state: (batch, n, n).
# ==========================================================================================

class JLinear(nn.Module):
    """Constant."""

    def __init__(self, n):
        super().__init__()
        self.J_ = nn.Parameter(torch.randn(n, n))
        nn.init.kaiming_normal_(self.J_)

    def forward(self, x):
        return (self.J_ - self.J_.T).expand(x.shape[0], -1, -1)


class JDefault(nn.Module):
    """A network gives the entries above the diagonal."""

    def __init__(self, n, hidden_dim, depth, net):
        super().__init__()
        self.n = n
        self.J_ = net(n, hidden_dim, n * (n - 1) // 2, depth)

    def forward(self, x):
        row, col = torch.triu_indices(self.n, self.n, offset=1, device=x.device)
        upper = x.new_zeros(x.shape[0], self.n, self.n)
        upper[:, row, col] = self.J_(x)
        return upper.transpose(1, 2) - upper


def excitation(n, hidden_dim):
    return nn.Sequential(nn.Linear(n, hidden_dim), nn.SiLU(inplace=True),
                         nn.Linear(hidden_dim, hidden_dim))


def sigmoid_gates(net, x):
    """Gates of the hidden channels, and ones for the n constant channels."""
    return torch.cat([torch.sigmoid(net(x)), torch.ones_like(x)], dim=-1).unsqueeze(-1)


class JSigmoid(nn.Module):
    """Constant factors with a state-dependent gate between them."""

    def __init__(self, n, hidden_dim):
        super().__init__()
        self.J1 = nn.Parameter(torch.randn(n, n + hidden_dim).T)
        self.J2 = nn.Parameter(torch.randn(n + hidden_dim, n).T)
        self.J_sigma = excitation(n, hidden_dim)
        nn.init.kaiming_normal_(self.J1)
        nn.init.kaiming_normal_(self.J2)

    def forward(self, x):
        left = self.J2 @ (sigmoid_gates(self.J_sigma, x) * self.J1)
        return left - left.transpose(1, 2)


class RLinear(nn.Module):
    """Constant."""

    def __init__(self, n):
        super().__init__()
        self.R_ = nn.Parameter(torch.randn(n, n))
        nn.init.kaiming_normal_(self.R_)

    def forward(self, x):
        R = self.R_.T @ self.R_ / math.sqrt(self.R_.shape[0])
        return R.expand(x.shape[0], -1, -1)


class RQuadratic(nn.Module):
    """The factor of R is affine in the state."""

    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n + 1, n ** 2))
        nn.init.kaiming_normal_(self.weight)

    def forward(self, x):
        n = x.shape[1]
        factor = (torch.cat([x, torch.ones_like(x[:, :1])], dim=1) @ self.weight).view(-1, n, n)
        return factor @ factor.transpose(1, 2) / math.sqrt(n)


class RDefault(nn.Module):
    """A network gives the factor of R."""

    def __init__(self, n, hidden_dim, depth, net):
        super().__init__()
        self.R_ = net(n, hidden_dim, n ** 2, depth)

    def forward(self, x):
        n = x.shape[1]
        factor = self.R_(x).view(-1, n, n)
        return factor @ factor.transpose(1, 2) / math.sqrt(n)


class RSigmoid(nn.Module):
    """Constant factors with a state-dependent gate between them."""

    def __init__(self, n, hidden_dim):
        super().__init__()
        self.R_ = nn.Parameter(torch.randn(n, n + hidden_dim).T)
        self.R_sigma = excitation(n, hidden_dim)
        nn.init.kaiming_normal_(self.R_)

    def forward(self, x):
        return self.R_.T @ (sigmoid_gates(self.R_sigma, x) * self.R_)


class Huber(nn.Module):
    """Makes the Hamiltonian nonnegative."""

    def forward(self, x):
        return F.huber_loss(x, torch.zeros_like(x), reduction="none")


class GradH(nn.Module):
    """A network gives H; its gradient comes from autograd."""

    def __init__(self, n, hidden_dim, depth, net, positive=False):
        super().__init__()
        H = net(n, hidden_dim, 1, depth)
        self.H = nn.Sequential(H, Huber()) if positive else H

    def forward(self, x):
        create_graph = torch.is_grad_enabled()
        with torch.enable_grad():
            x = x.detach().requires_grad_(True)
            return torch.autograd.grad(self.H(x).sum(), x, create_graph=create_graph)[0]


class GradHLinear(nn.Module):
    """H(x) = x^T Q Q^T x / 2 + b^T x."""

    def __init__(self, n):
        super().__init__()
        self.Q_ = nn.Parameter(torch.randn(n, n))
        self.bias = nn.Parameter(torch.randn(n))
        nn.init.kaiming_normal_(self.Q_)

    def H(self, x):
        return 0.5 * ((x @ self.Q_) ** 2).sum(-1, keepdim=True) + (x @ self.bias)[:, None]

    def forward(self, x):
        return F.linear(x, self.Q_ @ self.Q_.T, bias=self.bias)


class GLinear(nn.Module):
    """Constant."""

    def __init__(self, dim):
        super().__init__()
        self.G_ = nn.Parameter(torch.randn(1, dim))

    def forward(self, x):
        return self.G_.expand(x.shape[0], -1)


class GKnown(nn.Module):
    """Prior knowledge: a fixed input matrix, one row per state and one column per input."""

    def __init__(self, value):
        super().__init__()
        self.register_buffer("G_", torch.tensor(value, dtype=torch.float32).view(1, -1))

    def forward(self, x):
        return self.G_.expand(x.shape[0], -1)


# Each entry builds a module from (n, hidden_dim, depth); G also needs its output size.
J_TYPES = {
    "linear": lambda n, h, d: JLinear(n),
    "default": lambda n, h, d: JDefault(n, h, d, MLP),
    "default_kan": lambda n, h, d: JDefault(n, h, d, KAN),
    "sigmoid": lambda n, h, d: JSigmoid(n, h),
}
R_TYPES = {
    "linear": lambda n, h, d: RLinear(n),
    "quadratic": lambda n, h, d: RQuadratic(n),
    "default": lambda n, h, d: RDefault(n, h, d, MLP),
    "default_kan": lambda n, h, d: RDefault(n, h, d, KAN),
    "sigmoid": lambda n, h, d: RSigmoid(n, h),
}
GRAD_H_TYPES = {
    "linear": lambda n, h, d: GradHLinear(n),
    "gradient": lambda n, h, d: GradH(n, h, d, MLP),
    "gradient_positive": lambda n, h, d: GradH(n, h, d, MLP, positive=True),
    "gradient_kan": lambda n, h, d: GradH(n, h, d, KAN),
    "gradient_kan_positive": lambda n, h, d: GradH(n, h, d, KAN, positive=True),
}
G_TYPES = {
    "linear": lambda n, h, d, out: GLinear(out),
    "mlp": lambda n, h, d, out: MLP(n, h, out, d),
    "kan": lambda n, h, d, out: KAN(n, h, out, d),
}


class PHNNModel(nn.Module):
    """The port-Hamiltonian structure, in scaled coordinates."""

    def __init__(self, n, m, hidden_dim, depth, J, R, grad_H, G, G_known=None):
        super().__init__()
        self.n, self.m = n, m
        self.J = J_TYPES[J](n, hidden_dim, depth)
        self.R = R_TYPES[R](n, hidden_dim, depth)
        self.grad_H = GRAD_H_TYPES[grad_H](n, hidden_dim, depth)
        self.G = G_TYPES[G](n, hidden_dim, depth, n * m) if G_known is None else GKnown(G_known)

    def param_groups(self):
        """The constant and linear parametrizations have no weight decay."""
        no_decay = (JLinear, RLinear, RQuadratic, GradHLinear, GLinear)
        return [{"params": part.parameters(), **({"weight_decay": 0} if isinstance(part, no_decay) else {})}
                for part in (self.J, self.R, self.grad_H, self.G)]

    def Gmat(self, x):
        return self.G(x).view(-1, self.n, self.m)

    def forward(self, x, u):
        """dx/dt (batch, n) and y (batch, m)."""
        gH = self.grad_H(x).unsqueeze(-1)
        G = self.Gmat(x)
        xdot = (self.J(x) - self.R(x)) @ gH + G @ u.unsqueeze(-1)
        return xdot.squeeze(-1), (G.transpose(1, 2) @ gH).squeeze(-1)


# ==========================================================================================
# MODEL, IN PHYSICAL UNITS: what the platform saves, reloads and evaluates
# ==========================================================================================

class Scaler(nn.Module):
    """scaled = (values - center) / scale + shift, per feature and in float64."""

    def __init__(self, center, scale, shift):
        super().__init__()
        for name, value in (("center", center), ("scale", scale), ("shift", shift)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float64))

    def transform(self, values):
        return (values.double() - self.center) / self.scale + self.shift

    def inverse(self, values):
        return (values.double() - self.shift) * self.scale + self.center


class ISOPHNN(nn.Module):
    """The learned model behind the interface of benchmark_platform/test/evaluator.py.

    The runner stores the constructor arguments to rebuild the model, so they are plain
    numbers, text and lists. `scalers` has the arguments of Scaler for x, u, xdot and y.
    The networks are float32 and the integration float64; results have the dtype of x.

    hamiltonian, J, R and G are the learned functions, evaluated at the scaled state. They
    form a port-Hamiltonian system in physical units only when nothing is scaled.
    """

    def __init__(self, n, m, hidden_dim, depth, J, R, grad_H, G, scalers, dt, G_known=None):
        super().__init__()
        self.state_dim = n
        self.dt = dt
        self.model = PHNNModel(n, m, hidden_dim, depth, J, R, grad_H, G, G_known)
        self.scalers = nn.ModuleDict({name: Scaler(*args) for name, args in scalers.items()})

    def _scaled(self, x):
        return self.scalers["x"].transform(x).float()

    def _predict(self, x, u):
        return self.model(self._scaled(x), self.scalers["u"].transform(u).float())

    def hamiltonian(self, x):
        return self.model.grad_H.H(self._scaled(x)).squeeze(-1).to(x)

    def J(self, x):
        return self.model.J(self._scaled(x)).to(x)

    def R(self, x):
        return self.model.R(self._scaled(x)).to(x)

    def G(self, x):
        return self.model.Gmat(self._scaled(x)).to(x)

    @torch.no_grad()  # grad H enables autograd itself
    def output(self, x, u):
        return self.scalers["y"].inverse(self._predict(x, u)[1]).to(x)

    @torch.no_grad()
    def vector_field(self, x, u):
        return self.scalers["xdot"].inverse(self._predict(x, u)[0]).to(x)

    @torch.no_grad()
    def forward(self, x, u):
        """One Dormand-Prince (fifth-order) step, with the input held constant."""
        h, z = self.dt, x.double()

        def f(z):
            return self.vector_field(z, u)

        k1 = f(z)
        k2 = f(z + h * (1/5 * k1))
        k3 = f(z + h * (3/40*k1 + 9/40*k2))
        k4 = f(z + h * (44/45*k1 - 56/15*k2 + 32/9*k3))
        k5 = f(z + h * (19372/6561*k1 - 25360/2187*k2 + 64448/6561*k3 - 212/729*k4))
        k6 = f(z + h * (9017/3168*k1 - 355/33*k2 + 46732/5247*k3 + 49/176*k4 - 5103/18656*k5))
        z = z + h * (35/384*k1 + 500/1113*k3 + 125/192*k4 - 2187/6784*k5 + 11/84*k6)
        return z.to(x)


# ==========================================================================================
# DATA
# ==========================================================================================

def uniform_step(T):
    """Time step shared by all trajectories, from their time grids (runs, samples)."""
    T = T.double()
    if T.shape[1] < 2 * EDGE + 1:
        raise ValueError(f"trajectories need at least {2 * EDGE + 1} samples, got {T.shape[1]}")
    dt = (T[:, -1] - T[:, 0]).mean() / (T.shape[1] - 1)
    expected = T[:, :1] + dt * torch.arange(T.shape[1], dtype=T.dtype)
    # The tolerance allows for the rounding of float32 times.
    if not (dt > 0 and ((T - expected).abs() <= 5e-4 * dt).all()):
        raise ValueError("the method needs one uniform time step, shared by all trajectories")
    return dt.item()


def sixth_order_difference(X, dt):
    """Centered seven-point derivative: (runs, samples, n) -> (runs, samples - 6, n)."""
    return (45 * (X[:, 4:-2] - X[:, 2:-4])
            - 9 * (X[:, 5:-1] - X[:, 1:-5])
            + (X[:, 6:] - X[:, :-6])) / (60 * dt)


def fit_scaler(values, mode):
    """Arguments of Scaler for samples (N, features). Constant features are not rescaled."""
    center = torch.zeros_like(values[0])
    scale, shift = torch.ones_like(center), torch.zeros_like(center)
    eps = torch.finfo(values.dtype).eps
    if mode == "minmax":  # to [-1, 1]
        center = values.amin(dim=0)
        span = values.amax(dim=0) - center
        scale = torch.where(span < 10 * eps, torch.ones_like(span), span) / 2
        shift = torch.full_like(center, -1.0)
    elif mode == "standard":
        variance, center = torch.var_mean(values, dim=0, correction=0)
        n = len(values)
        constant = variance <= n * eps * variance + (n * eps * center) ** 2
        scale = torch.where(constant, torch.ones_like(variance), variance.sqrt())
    return center.tolist(), scale.tolist(), shift.tolist()


# ==========================================================================================
# TRAINING
# ==========================================================================================

def normalized_mse(pred, target):
    """MSE relative to the variance of the target, pooled over the batch and all channels.

    Reconstructed after the normalized MAE of the original code, which divides by a pooled
    standard deviation. The original normalized_mse was not available.
    """
    return F.mse_loss(pred, target) / (target.var() + 1e-6)


LOSSES = {"normalized_mse": normalized_mse, "mse": F.mse_loss}


def check_hparams(hparams):
    missing, unknown = HPARAMS - set(hparams), set(hparams) - HPARAMS
    if missing or unknown:
        raise ValueError(f"Hyperparameters do not match. Missing: {sorted(missing)}. "
                         f"Unknown: {sorted(unknown)}.")
    # YAML reads numbers such as 1e-3, without a decimal point, as text.
    text = [k for k, v in hparams.items() if isinstance(v, str) and k not in TEXT_HPARAMS]
    if text:
        raise ValueError(f"These hyperparameters must not be text: {sorted(text)}. "
                         "Write 0.001 or 1.0e-3 instead of 1e-3.")
    for key, options in (("J", J_TYPES), ("R", R_TYPES), ("grad_H", GRAD_H_TYPES),
                         ("G", G_TYPES), ("loss_fn", LOSSES)):
        if hparams[key] not in options:
            raise ValueError(f"Unknown {key} '{hparams[key]}'. Available: {list(options)}")
    for key, lowest in (("epochs", 1), ("batch_size", 2), ("hidden_dim", 1), ("depth", 1),
                        ("log_every", 1)):
        if hparams[key] < lowest:
            raise ValueError(f"{key} must be at least {lowest}")
    if not 0.0 <= hparams["warmup_fraction"] < 1.0:
        raise ValueError("warmup_fraction must be at least 0 and below 1")


def fit(model, data, hparams, report=None):
    """Train on scaled samples (x, u, xdot, y). The final weights are kept."""
    epochs, batch_size = hparams["epochs"], hparams["batch_size"]
    criterion, output_weight = LOSSES[hparams["loss_fn"]], hparams["output_weight"]
    n_samples = len(data[0])
    # The variance of a single sample is undefined, so a last batch of one is skipped.
    starts = [s for s in range(0, n_samples, batch_size) if n_samples - s > 1]
    total_steps = epochs * len(starts)
    warmup = hparams["warmup_fraction"] * total_steps

    def lr_factor(step):
        if step < warmup:
            return step / warmup
        return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    optimizer = torch.optim.AdamW(model.param_groups(), lr=hparams["learning_rate"],
                                  weight_decay=hparams["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    shuffle = torch.Generator().manual_seed(hparams["seed"])

    model.train()
    for epoch in range(1, epochs + 1):
        order = torch.randperm(n_samples, generator=shuffle)
        sums = torch.zeros(3)
        for start in starts:
            idx = order[start:start + batch_size]
            x, u, xdot, y = (a[idx] for a in data)
            xdot_hat, y_hat = model(x, u)
            loss_xdot, loss_y = criterion(xdot_hat, xdot), criterion(y_hat, y)
            loss = loss_xdot + output_weight * loss_y

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            learning_rate = optimizer.param_groups[0]["lr"]  # the one used in this step
            scheduler.step()
            sums += torch.stack([loss, loss_xdot, loss_y]).detach()

        mean, mean_xdot, mean_y = (sums / len(starts)).tolist()
        # Once per epoch: a full run has millions of steps, too many for the app to keep.
        if report is not None:
            report(mean, epoch * len(starts), total_steps, learning_rate)
        if not math.isfinite(mean):
            raise RuntimeError(f"Training diverged: the loss is not finite in epoch {epoch}.")
        if epoch % hparams["log_every"] == 0 or epoch in (1, epochs):
            print(f"epoch {epoch:>5}/{epochs}  loss {mean:.3e}  "
                  f"(derivatives {mean_xdot:.3e}, outputs {mean_y:.3e})")


def train(train_data, hparams, track="ios", report=None):
    if track != "ios":
        raise ValueError(
            "ISO-pHNN learns from measured states, which the input-output track does "
            "not provide. Choose the input-state-output track."
        )
    check_hparams(hparams)

    samples = [train_data[i] for i in range(len(train_data))]
    X, U, Y = (torch.stack([s[key] for s in samples]).double()
               for key in ("trajectory", "inputs", "outputs"))
    if hparams["G_known"] is not None:
        if torch.tensor(hparams["G_known"]).shape != (X.shape[-1], U.shape[-1]):
            raise ValueError(f"G_known must have {X.shape[-1]} rows and {U.shape[-1]} columns")
        if any(hparams[f"normalize_{name}"] for name in ("x", "u", "y", "xdot")):
            raise ValueError("G_known is in physical units: set every normalize_ option to false")
    dt = uniform_step(torch.stack([s["time"] for s in samples]))

    raw = {"x": X[:, EDGE:-EDGE], "u": U[:, EDGE:-EDGE],
           "xdot": sixth_order_difference(X, dt), "y": Y[:, EDGE:-EDGE]}
    raw = {name: values.flatten(0, 1) for name, values in raw.items()}
    if len(raw["x"]) < 2:
        raise ValueError("the training data are too short")
    modes = {"x": "minmax", "u": "standard", "xdot": "standard", "y": "standard"}
    scalers = {name: fit_scaler(raw[name], mode if hparams[f"normalize_{name}"] else "identity")
               for name, mode in modes.items()}
    data = [Scaler(*scalers[name]).transform(raw[name]).float() for name in modes]
    print(f"{len(samples)} trajectories, {len(data[0])} samples, dt = {dt:.6g}")

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(hparams["seed"])
        model = ISOPHNN(
            X.shape[-1], U.shape[-1], hparams["hidden_dim"], hparams["depth"],
            hparams["J"], hparams["R"], hparams["grad_H"], hparams["G"], scalers, dt,
            G_known=hparams["G_known"],
        )
        fit(model.model, data, hparams, report)
    return model.eval()
