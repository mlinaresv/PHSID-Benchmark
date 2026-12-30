"""GP-PHS submission: a Gaussian process port-Hamiltonian model.

Upload it in the app together with examples/gp-phs/hparams.yaml, and choose the
input-state-output track: the method learns from measured states, so it does not run on
the input-output track. It needs gpytorch: pip install "phs-benchmark[gp]"

Summary:
    Model:    dx/dt = (J - R) grad H(x) + B u,  y = B^T grad H(x)
    Learns:   H as a Gaussian process, and constant matrices J - R and B (B can be given)
    Data:     num_points samples spread over the visited states; derivatives by finite differences
    Loss:     negative log marginal likelihood of the derivatives; the outputs are not used
    Training: Adam on the kernel and the matrices, then H follows in closed form

H is a Gaussian process, so (J - R) grad H is one too, with a kernel that depends on (J - R).
The hyperparameters and the free entries of (J - R) maximize the marginal likelihood of the
state derivatives. B is given, or learned in the same way. The measured outputs are not used.

Ported from the original GP-PHS code. Differences:
    - An exact GP cannot use every sample: num_points of them are chosen to cover the states.
    - State derivatives are sixth-order finite differences of the measured states.
    - Initial values are relative to the scale of the data. Positive hyperparameters are
      learned as logarithms, because their sizes differ by many orders between systems.
    - It runs in float64, with Cholesky factorizations at any number of points.
    - B can be learned (B_known: null). The original always needs it.
    - The state-dependent (J - R) of the motor is left out: no benchmark system needs it.
"""

import math

import torch
from torch import nn

try:
    import gpytorch
    from gpytorch.constraints import GreaterThan, Positive
    from gpytorch.likelihoods import MultitaskGaussianLikelihood
except ImportError as error:
    raise ImportError(
        f'This submission needs gpytorch ({error}). Install it with: pip install "phs-benchmark[gp]"'
    ) from error


HPARAMS = {
    "seed", "num_points",
    "B_known", "JR_initial", "JR_trainable",
    "initial_lengthscale", "function_noise", "derivative_noise",
    "steps", "learning_rate", "log_every",
}

# Samples lost at each end of a trajectory by the seven-point derivative.
EDGE = 3
# Lower bound of the learned noise variances.
MIN_NOISE = 1e-6


# ==========================================================================================
# GAUSSIAN PROCESS, used for training
# ==========================================================================================

def log_scale(constraint, *bound):
    """A gpytorch constraint whose parameter is a logarithm."""
    return constraint(*bound, transform=torch.exp, inv_transform=torch.log)


class PHSKernel(gpytorch.kernels.Kernel):
    """Joint covariance of H(x) and (J - R) grad H(x), when H has an RBF kernel.

    Every point has 1 + n outputs, H first, and they are kept together in the matrix.
    """

    has_lengthscale = True

    def __init__(self, JR_initial, JR_trainable):
        super().__init__(ard_num_dims=len(JR_initial), lengthscale_constraint=log_scale(Positive))
        self.register_buffer("JR_fixed", JR_initial.clone())
        self.register_buffer("mask", JR_trainable.clone())
        self.JR_free = nn.Parameter(JR_initial[JR_trainable].clone())

    def JR(self):
        return self.JR_fixed.masked_scatter(self.mask, self.JR_free)

    def forward(self, x1, x2, diag=False, **params):
        A, scale = self.JR(), self.lengthscale.squeeze(-2)
        n = x1.shape[-1]
        if diag:  # x1 == x2: the RBF is 1 and the covariance of grad H is diag(1 / scale^2)
            derivatives = (A / scale).square().sum(-1).expand(*x1.shape[:-1], n)
            return torch.cat([torch.ones_like(x1[..., :1]), derivatives], dim=-1).flatten(-2)

        z = (x1.unsqueeze(-2) - x2.unsqueeze(-3)) / scale
        d = z / scale
        rbf = torch.exp(-0.5 * z.square().sum(-1))[..., None, None]
        Ad = d @ A.T
        H_H = torch.ones_like(rbf)
        H_f = Ad.unsqueeze(-2)
        f_H = -Ad.unsqueeze(-1)
        f_f = (A / scale.square()) @ A.T - Ad.unsqueeze(-1) * Ad.unsqueeze(-2)
        blocks = torch.cat([torch.cat([H_H, H_f], dim=-1), torch.cat([f_H, f_f], dim=-1)], dim=-2)
        return (rbf * blocks).transpose(-3, -2).flatten(-2).flatten(-3, -2)

    def num_outputs_per_input(self, x1, x2):
        return x1.shape[-1] + 1


class GPModelWithDerivatives(gpytorch.models.ExactGP):
    """The GP of [H, (J - R) grad H], observed as [0, xdot - B u]. B is learned if B_known is None."""

    def __init__(self, x, xdot, u, likelihood, JR_initial, JR_trainable, B_known=None):
        B = x.new_zeros(x.shape[1], u.shape[1]) if B_known is None else B_known
        super().__init__(x, self.observations(xdot, u, B), likelihood)
        self.register_buffer("xdot", xdot)
        self.register_buffer("u", u)
        self.B = nn.Parameter(B, requires_grad=B_known is None)
        self.mean_module = gpytorch.means.ConstantMeanGrad()
        self.covar_module = gpytorch.kernels.ScaleKernel(
            PHSKernel(JR_initial, JR_trainable), outputscale_constraint=log_scale(Positive))

    def forward(self, x):
        return gpytorch.distributions.MultitaskMultivariateNormal(
            self.mean_module(x), self.covar_module(x))

    @staticmethod
    def observations(xdot, u, B):
        # H is not measured: its column holds zeros, which the huge function_noise cancels.
        return torch.cat([torch.zeros_like(xdot[:, :1]), xdot - u @ B.T], dim=1)

    def targets(self):
        """The observations for the current B."""
        return self.observations(self.xdot, self.u, self.B)


def build_gp(x, xdot, u, hparams):
    """The GP and its likelihood at their initial values."""
    n = x.shape[1]
    B = None if hparams["B_known"] is None else x.new_tensor(hparams["B_known"])
    f = xdot if B is None else xdot - u @ B.T
    span, f_std = x.amax(0) - x.amin(0), f.std(0)
    if not (span > 0).all() or not (f_std > 0).all():
        raise ValueError("every state and its derivative must vary in the training data")

    likelihood = MultitaskGaussianLikelihood(
        num_tasks=n + 1, has_global_noise=False,
        noise_constraint=log_scale(GreaterThan, MIN_NOISE)).double()
    likelihood.task_noises = torch.cat([
        x.new_tensor([hparams["function_noise"]]),
        (hparams["derivative_noise"] * f_std) ** 2 + 2 * MIN_NOISE,
    ])

    model = GPModelWithDerivatives(
        x, xdot, u, likelihood,
        x.new_tensor(hparams["JR_initial"]), torch.tensor(hparams["JR_trainable"]), B,
    ).double()
    lengthscale = hparams["initial_lengthscale"] * span
    model.covar_module.base_kernel.lengthscale = lengthscale
    # Gradients of H have a standard deviation of sqrt(outputscale) / lengthscale.
    model.covar_module.outputscale = (f_std.mean() * lengthscale.mean()) ** 2
    return model, likelihood


# ==========================================================================================
# MODEL: what the platform saves, reloads and evaluates
# ==========================================================================================

class GPPHS(nn.Module):
    """Posterior mean of the GP behind the interface of benchmark_platform/test/evaluator.py.

    The runner rebuilds the model from its constructor arguments and state_dict, so the
    result of the training is stored in buffers. With k_i the scaled RBF at training point i,
        H(x) = c + sum_i k_i(x) (a_i + (x - x_i) . w_i),    w_i = (J - R)^T alpha_i / l^2,
    where a_i and alpha_i are the weights of H and of the derivatives. Weights and
    integration are float64; results have the dtype of the state passed in.
    """

    def __init__(self, n, m, num_points, dt):
        super().__init__()
        self.state_dim = n
        self.dt = dt
        for name, shape in (("points", (num_points, n)), ("weights", (num_points, n)),
                            ("offsets", (num_points,)), ("constant", ()), ("outputscale", ()),
                            ("lengthscale", (n,)), ("JR", (n, n)), ("B", (n, m))):
            self.register_buffer(name, torch.zeros(shape, dtype=torch.float64))

    @torch.no_grad()
    def set_posterior(self, gp, likelihood):
        """Condition the trained GP on its training data."""
        x, y = gp.train_inputs[0], gp.targets()
        gp.train()
        prior = gp(x)
        L = torch.linalg.cholesky(likelihood(prior).covariance_matrix)
        alpha = torch.cholesky_solve((y - prior.mean).reshape(-1, 1), L).view(y.shape)

        kernel = gp.covar_module.base_kernel
        self.points.copy_(x)
        self.lengthscale.copy_(kernel.lengthscale.squeeze(0))
        self.outputscale.copy_(gp.covar_module.outputscale)
        self.constant.copy_(gp.mean_module.constant.squeeze())
        self.JR.copy_(kernel.JR())
        self.B.copy_(gp.B)
        self.weights.copy_(alpha[:, 1:] @ self.JR / self.lengthscale ** 2)
        # Includes the constant part of (x - x_i) . w_i, see _terms.
        self.offsets.copy_(alpha[:, 0] - (self.points * self.weights).sum(-1))

    def _terms(self, x):
        """k_i(x), and the terms of the sum that gives H(x): (batch, num_points) each."""
        z, p = x / self.lengthscale, self.points / self.lengthscale
        distance = z.square().sum(-1, keepdim=True) - 2 * z @ p.T + p.square().sum(-1)
        k = self.outputscale * torch.exp(-0.5 * distance)
        return k, k * (self.offsets + x @ self.weights.T)

    def hamiltonian(self, x):
        return (self.constant + self._terms(x.to(self.points))[1].sum(-1)).to(x)

    def grad_H(self, x):
        x = x.to(self.points)
        k, terms = self._terms(x)
        return (k @ self.weights
                - (x * terms.sum(-1, keepdim=True) - terms @ self.points) / self.lengthscale ** 2)

    def J(self, x):
        return (0.5 * (self.JR - self.JR.T)).expand(x.shape[0], -1, -1).to(x)

    def R(self, x):
        return (-0.5 * (self.JR + self.JR.T)).expand(x.shape[0], -1, -1).to(x)

    def G(self, x):
        return self.B.expand(x.shape[0], -1, -1).to(x)

    @torch.no_grad()  # grad_H is in closed form
    def output(self, x, u):
        return (self.grad_H(x) @ self.B).to(x)

    @torch.no_grad()
    def vector_field(self, x, u):
        return (self.grad_H(x) @ self.JR.T + u.to(self.B) @ self.B.T).to(x)

    @torch.no_grad()
    def forward(self, x, u):
        """One RK4 step, with the input held constant."""
        x0 = x.to(self.points)
        k1 = self.vector_field(x0, u)
        k2 = self.vector_field(x0 + self.dt / 2 * k1, u)
        k3 = self.vector_field(x0 + self.dt / 2 * k2, u)
        k4 = self.vector_field(x0 + self.dt * k3, u)
        return (x0 + self.dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)).to(x)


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


def covering_points(x, count, seed):
    """Indices of `count` samples spread over the visited states (farthest-point sampling).

    A random choice would hardly include short transients, such as those of the RLC circuit.
    """
    if count > len(x):
        raise ValueError(f"num_points is {count}, but there are only {len(x)} samples")
    span = x.amax(0) - x.amin(0)
    z = x / torch.where(span > 0, span, torch.ones_like(span))
    generator = torch.Generator().manual_seed(seed)
    chosen = [torch.randint(len(z), (), generator=generator).item()]
    distance = torch.full_like(z[:, 0], math.inf)
    while len(chosen) < count:
        distance = torch.minimum(distance, (z - z[chosen[-1]]).square().sum(-1))
        chosen.append(distance.argmax().item())
    return torch.tensor(chosen)


# ==========================================================================================
# TRAINING
# ==========================================================================================

def check_hparams(hparams, n, m):
    missing, unknown = HPARAMS - set(hparams), set(hparams) - HPARAMS
    if missing or unknown:
        raise ValueError(f"Hyperparameters do not match. Missing: {sorted(missing)}. "
                         f"Unknown: {sorted(unknown)}.")
    # YAML reads numbers such as 1e8, without a decimal point and a sign, as text.
    text = [k for k, v in hparams.items() if isinstance(v, str)]
    if text:
        raise ValueError(f"These hyperparameters must be numbers, not text: {sorted(text)}. "
                         "Write 1.0e+8 instead of 1e8.")
    for key, columns in (("B_known", m), ("JR_initial", n), ("JR_trainable", n)):
        rows = hparams[key]
        if key == "B_known" and rows is None:  # B is learned
            continue
        if not (isinstance(rows, list) and len(rows) == n
                and all(isinstance(row, list) and len(row) == columns for row in rows)):
            raise ValueError(f"{key} must have {n} rows and {columns} columns, got {rows}")
        kind = bool if key == "JR_trainable" else (int, float)
        if not all(isinstance(v, kind) for row in rows for v in row):
            raise ValueError(f"{key} must contain only "
                             f"{'true and false' if kind is bool else 'numbers'}, got {rows}")
    for key, lowest in (("num_points", 2), ("steps", 1), ("log_every", 1)):
        if hparams[key] < lowest:
            raise ValueError(f"{key} must be at least {lowest}")
    for key in ("initial_lengthscale", "function_noise", "derivative_noise", "learning_rate"):
        if not hparams[key] > 0:
            raise ValueError(f"{key} must be positive")


def fit(model, likelihood, hparams, report=None):
    """Minimize the negative marginal log likelihood. The final values are kept."""
    x = model.train_inputs[0]
    steps, learning_rate = hparams["steps"], hparams["learning_rate"]
    kernel = model.covar_module.base_kernel
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    # The parameters of the likelihood are also parameters of the model.
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    model.train()
    for step in range(1, steps + 1):
        optimizer.zero_grad()
        loss = -mll(model(x), model.targets())
        loss.backward()
        optimizer.step()
        value = loss.item()
        if report is not None:
            report(value, step, steps, learning_rate)
        if not math.isfinite(value):
            raise RuntimeError(f"Training diverged: the loss is not finite in step {step}.")
        if step % hparams["log_every"] == 0 or step in (1, steps):
            lengthscale = ", ".join(f"{v:.3g}" for v in kernel.lengthscale.flatten().tolist())
            free = ", ".join(f"{v:.4g}" for v in kernel.JR_free.tolist())
            print(f"step {step:>5}/{steps}  loss {value:.4f}  lengthscale [{lengthscale}]  "
                  f"learned J - R entries [{free}]"
                  + (f"  B {[[round(v, 4) for v in row] for row in model.B.tolist()]}"
                     if model.B.requires_grad else ""))


def train(train_data, hparams, track="ios", report=None):
    if track != "ios":
        raise ValueError(
            "GP-PHS learns from measured states, which the input-output track does "
            "not provide. Choose the input-state-output track."
        )
    samples = [train_data[i] for i in range(len(train_data))]
    X, U = (torch.stack([s[key] for s in samples]).double() for key in ("trajectory", "inputs"))
    n, m = X.shape[-1], U.shape[-1]
    check_hparams(hparams, n, m)
    dt = uniform_step(torch.stack([s["time"] for s in samples]))

    x = X[:, EDGE:-EDGE].flatten(0, 1)
    xdot, u = sixth_order_difference(X, dt).flatten(0, 1), U[:, EDGE:-EDGE].flatten(0, 1)
    chosen = covering_points(x, hparams["num_points"], hparams["seed"])
    print(f"{len(samples)} trajectories, {len(chosen)} of {len(x)} samples used, dt = {dt:.6g}")

    # Above this size gpytorch would switch to approximate, random solvers.
    with gpytorch.settings.max_cholesky_size(len(chosen) * (n + 1) + 1):
        gp, likelihood = build_gp(x[chosen], xdot[chosen], u[chosen], hparams)
        fit(gp, likelihood, hparams, report)
        model = GPPHS(n, m, len(chosen), dt)
        model.set_posterior(gp, likelihood)

    lowest = torch.linalg.eigvalsh(model.R(x[:1])[0]).min().item()
    if lowest < -1e-9:
        print(f"[warning] the learned R has a negative eigenvalue ({lowest:.3g}): the model is "
              "not passive")
    return model.eval()
