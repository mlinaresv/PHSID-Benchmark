"""PHNN-SINDy-KAN submission: a port-Hamiltonian model with sparse polynomial terms.

Upload it in the app together with examples/phnn-sindy-kan/hparams.yaml, and choose the
input-state-output track: the method learns from measured states, so it does not run on
the input-output track. It needs pykan: pip install "phs-benchmark[kan]"

Summary:
    Model:    dx/dt = (J(x) - R) grad H(x) + B u,  y = B^T grad H(x)
    Learns:   sparse polynomials for H and J, and constant matrices R and B (B can be given)
    Data:     smoothed states and their derivatives (Savitzky-Golay filter), normalized
    Loss:     error of the derivatives and outputs, plus a penalty that keeps few terms
    Training: Adam, guided by spline networks (KAN) trained together; keeps the best validation model

H, J, R (and B, unless it is given) are KANs whose edge functions are tied to polynomials.
Three versions of the model are trained together:
    kan   the spline functions themselves
    S     polynomials fitted to the splines by least squares, at every step
    L     free polynomial coefficients Lambda, kept sparse and pulled towards S
The L version is the result, and the only one that is evaluated.

Training matches derivatives and outputs, in normalized coordinates (see Normalization).
"""

import copy
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import savgol_filter
from torch import nn

try:
    from kan.KANLayer import KANLayer
except ImportError as error:
    raise ImportError(
        f'This submission needs pykan ({error}). Install it with: pip install "phs-benchmark[kan]"'
    ) from error


SOURCES = ("kan", "S", "L")

HPARAMS = {
    "seed", "val_fraction", "val_every", "log_every",
    "sg_window", "sg_polyorder",
    "lib_H", "lib_J", "grid", "k", "grid_pad", "B_known",
    "epochs", "batch_size", "learning_rate", "grid_update_at",
    "lambda_output", "lam_kan", "lam_S", "lam_L", "lam1", "lam2", "lam_reg",
}


# Number of terms 1, z, z^2, ... in each library.
LIBRARIES = {"const": 1, "poly1": 2, "poly2": 3, "poly3": 4, "poly4": 5}


@contextmanager
def float64_default():
    """pykan creates its parameters with the default dtype; the method needs float64."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


# ==========================================================================================
# MODEL, IN NORMALIZED COORDINATES
# ==========================================================================================

class SindyKanBlock(nn.Module):
    """A KAN layer, and polynomials of the same shape: one per (output, input) edge."""

    def __init__(self, in_dim, out_dim, lib_name, grid=5, k=3, grid_range=(-1.0, 1.0),
                 ridge=1e-4):
        super().__init__()
        if lib_name not in LIBRARIES:
            raise ValueError(f"Unknown library '{lib_name}'. Available: {list(LIBRARIES)}")
        self.in_dim, self.out_dim = in_dim, out_dim
        self.T = LIBRARIES[lib_name]
        self.ridge = ridge
        self.layer = KANLayer(in_dim=in_dim, out_dim=out_dim, num=grid, k=k,
                              grid_range=list(grid_range))
        self.Lambda = nn.Parameter(torch.zeros(out_dim, in_dim, self.T))

    def lib(self, z):
        return torch.stack([z ** t for t in range(self.T)], dim=-1)

    def forward_kan(self, x):
        return self.layer(x)[0]

    def fit_xi(self, x):
        """Ridge least-squares fit of the polynomials to the spline of each edge.

        The result keeps the graph towards the splines, so the S loss trains them too.
        """
        postacts = self.layer(x)[2]                           # (B, out, in)
        Xi = x.new_zeros(self.out_dim, self.in_dim, self.T)
        eye = torch.eye(self.T, dtype=x.dtype, device=x.device)
        for i in range(self.in_dim):
            Theta = self.lib(x[:, i])                         # (B, T)
            A = Theta.t() @ Theta + self.ridge * eye
            rhs = Theta.t() @ postacts[:, :, i]               # (T, out)
            Xi[:, i, :] = torch.linalg.solve(A, rhs).t()
        return Xi

    def forward_poly(self, x, coeffs):
        return torch.einsum("bit,oit->bo", self.lib(x), coeffs)

    def update_grid(self, x):
        with torch.no_grad():
            self.layer.update_grid_from_samples(x)

    def edge_l1(self, x):
        return self.layer(x)[2].abs().mean(dim=0).sum()


class PHSindyKAN(nn.Module):
    """The port-Hamiltonian structure. `source` selects one of SOURCES."""

    def __init__(self, n, m, lib_H, lib_J, grid, k, grid_range, B_known=None):
        super().__init__()
        self.n, self.m = n, m
        self.H = SindyKanBlock(n, 1, lib_H, grid, k, grid_range)
        self.J = SindyKanBlock(n, n * n, lib_J, grid, k, grid_range)
        self.R = SindyKanBlock(1, n * n, "const", grid, k)
        if B_known is None:
            self.B = SindyKanBlock(1, n * m, "const", grid, k)
        else:
            self.B = None
            self.register_buffer("B_fixed", torch.as_tensor(B_known, dtype=torch.float64))

    def blocks(self):
        blocks = {"H": self.H, "J": self.J, "R": self.R}
        if self.B is not None:
            blocks["B"] = self.B
        return blocks

    @staticmethod
    def _dummy(x):
        """Input of the blocks that do not depend on the state."""
        return x.new_zeros(x.shape[0], 1)

    def fit_all_xi(self, x):
        return {name: block.fit_xi(x if name in ("H", "J") else self._dummy(x))
                for name, block in self.blocks().items()}

    def _eval(self, name, x, source, Xi):
        block = self.blocks()[name]
        if source == "kan":
            return block.forward_kan(x)
        return block.forward_poly(x, Xi[name] if source == "S" else block.Lambda)

    def Hfun(self, x, source="L", Xi=None):
        return self._eval("H", x, source, Xi)

    def gradH(self, x, source="L", Xi=None):
        with torch.enable_grad():
            x = x.detach().clone().requires_grad_(True)
            H = self.Hfun(x, source, Xi)
            return torch.autograd.grad(H.sum(), x, create_graph=True)[0]

    def Jmat(self, x, source="L", Xi=None):
        W = self._eval("J", x, source, Xi).view(-1, self.n, self.n)
        return W - W.transpose(-1, -2)

    def Rmat(self, x, source="L", Xi=None):
        M = self._eval("R", self._dummy(x), source, Xi).view(-1, self.n, self.n)
        return torch.bmm(M, M.transpose(-1, -2))

    def Bmat(self, x, source="L", Xi=None):
        if self.B is None:
            return self.B_fixed.expand(x.shape[0], self.n, self.m)
        return self._eval("B", self._dummy(x), source, Xi).view(-1, self.n, self.m)

    def dynamics_and_output(self, x, u, source="L", Xi=None):
        """dx/dt (batch, n) and y (batch, m), sharing grad H and B."""
        J = self.Jmat(x, source, Xi)
        R = self.Rmat(x, source, Xi)
        gH = self.gradH(x, source, Xi).unsqueeze(-1)
        B = self.Bmat(x, source, Xi)
        field = torch.bmm(J - R, gH).squeeze(-1) + torch.bmm(B, u.unsqueeze(-1)).squeeze(-1)
        return field, torch.bmm(B.transpose(1, 2), gH).squeeze(-1)


# ==========================================================================================
# MODEL, IN PHYSICAL UNITS: what the platform saves, reloads and evaluates
# ==========================================================================================

class PHNNSindyKAN(nn.Module):
    """The learned L model behind the interface of benchmark_platform/test/evaluator.py.

    The runner stores the constructor arguments to rebuild the model, so they are plain
    numbers and lists. d, su and tau are the scales of Normalization, and B_known is in
    physical units. Weights are float64; results have the dtype of the state passed in.
    """

    def __init__(self, n, m, lib_H, lib_J, grid, k, grid_range, d, su, tau, dt, B_known=None):
        super().__init__()
        self.state_dim = n
        scales = Normalization(np.array(d), np.array(su), tau)
        with float64_default():
            self.model = PHSindyKAN(
                n, m, lib_H, lib_J, grid, k, grid_range,
                B_known=None if B_known is None else scales.B_normalized(np.array(B_known)),
            )
        for name, value in (("d", d), ("su", su), ("tau", tau), ("dt", dt)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float64))

    def _normalized(self, x):
        return x.to(self.d) / self.d

    def hamiltonian(self, x):
        return self.model.Hfun(self._normalized(x)).squeeze(-1).to(x)

    def J(self, x):
        J = self.model.Jmat(self._normalized(x))
        return (self.d[:, None] * J * self.d / self.tau).to(x)

    def R(self, x):
        R = self.model.Rmat(self._normalized(x))
        return (self.d[:, None] * R * self.d / self.tau).to(x)

    def G(self, x):
        B = self.model.Bmat(self._normalized(x))
        return (self.d[:, None] * B / self.su / self.tau).to(x)

    def output(self, x, u):
        y = self.model.dynamics_and_output(self._normalized(x), u.to(self.su) / self.su)[1]
        return (y / (self.tau * self.su)).to(x)

    def vector_field(self, x, u):
        field = self.model.dynamics_and_output(self._normalized(x), u.to(self.su) / self.su)[0]
        return (field * self.d / self.tau).to(x)

    def forward(self, x, u):
        """One RK4 step, with the input held constant."""
        x0 = x.to(self.d)
        k1 = self.vector_field(x0, u)
        k2 = self.vector_field(x0 + self.dt / 2 * k1, u)
        k3 = self.vector_field(x0 + self.dt / 2 * k2, u)
        k4 = self.vector_field(x0 + self.dt * k3, u)
        return (x0 + self.dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)).to(x)


# ==========================================================================================
# DATA
# ==========================================================================================

@dataclass
class Normalization:
    """Scaling that keeps the port-Hamiltonian form.

    With x~ = x / d, u~ = u / su and t~ = t / tau (D and Su are the diagonal matrices):
        H~(x~) = H(D x~),            J~ = tau D^-1 J D^-1,   R~ = tau D^-1 R D^-1,
        B~ = tau D^-1 B Su,          y~ = tau Su y.
    """
    d: np.ndarray      # (n,) standard deviation of the states
    su: np.ndarray     # (m,) standard deviation of the inputs
    tau: float         # time scale that makes the normalized derivatives O(1)

    @classmethod
    def fit(cls, X, U, Xdot, floor=1e-12):
        d, su = X.std(axis=0), U.std(axis=0)
        for name, scale in (("state", d), ("input", su)):
            if not np.all(np.isfinite(scale)) or np.any(scale <= floor):
                raise ValueError(f"every {name} channel must be finite and vary in the training data")
        derivative_scale = (Xdot / d).std()
        if not np.isfinite(derivative_scale) or derivative_scale <= floor:
            raise ValueError("the state derivatives must be finite and vary in the training data")
        return cls(d=d, su=su, tau=float(1.0 / derivative_scale))

    def transform(self, X, U, Xdot, Y):
        arrays = (X / self.d, U / self.su, self.tau * Xdot / self.d, self.tau * Y * self.su)
        return tuple(torch.as_tensor(a) for a in arrays)

    def B_normalized(self, B):
        return self.tau * (B / self.d[:, None]) * self.su[None, :]


def output_residual_scale(Y, floor=1e-12):
    """RMS of each normalized output, used to balance the output loss, and which outputs
    are not identically zero."""
    rms = torch.sqrt(torch.mean(Y ** 2, dim=0))
    active = rms > floor
    if not torch.isfinite(rms).all() or not active.any():
        raise ValueError("the outputs must be finite and not all zero")
    return torch.where(active, rms, torch.ones_like(rms)), active


def split_runs(n_runs, val_fraction, seed):
    """Indices of the training and validation trajectories. Whole trajectories are held out."""
    if n_runs < 2:
        raise ValueError("at least 2 trajectories are needed, to keep one for validation")
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    n_val = min(max(1, round(val_fraction * n_runs)), n_runs - 1)
    order = np.random.default_rng(seed).permutation(n_runs)
    return np.sort(order[n_val:]), np.sort(order[:n_val])


def regression_data(samples, dt, window, polyorder):
    """Smoothed states, inputs, state derivatives and outputs of all samples, stacked.
    Derivatives come from a Savitzky-Golay filter, whose edges are dropped."""
    half = window // 2
    parts = []
    for sample in samples:
        x, u, y = (np.asarray(sample[key], dtype=np.float64)
                   for key in ("trajectory", "inputs", "outputs"))
        if len(x) < window:
            raise ValueError(f"trajectories need at least sg_window = {window} samples, got {len(x)}")
        smooth = savgol_filter(x, window, polyorder, axis=0)
        slope = savgol_filter(x, window, polyorder, deriv=1, delta=dt, axis=0)
        parts.append([a[half:-half] for a in (smooth, u, slope, y)])
    return tuple(np.concatenate(arrays) for arrays in zip(*parts))


# ==========================================================================================
# TRAINING
# ==========================================================================================

def check_hparams(hparams):
    missing, unknown = HPARAMS - set(hparams), set(hparams) - HPARAMS
    if missing or unknown:
        raise ValueError(f"Hyperparameters do not match. Missing: {sorted(missing)}. "
                         f"Unknown: {sorted(unknown)}.")
    # YAML reads numbers such as 2e-3, without a decimal point, as text.
    text = [k for k, v in hparams.items() if isinstance(v, str) and not k.startswith("lib_")]
    if text:
        raise ValueError(f"These hyperparameters must be numbers, not text: {sorted(text)}. "
                         "Write 0.002 or 2.0e-3 instead of 2e-3.")
    if hparams["epochs"] < 1:
        raise ValueError("epochs must be at least 1")
    if hparams["sg_window"] < 3 or hparams["sg_window"] % 2 == 0:
        raise ValueError("sg_window must be odd and at least 3")


def fit(model, data, val_data, hparams, report=None):
    """Train the three versions together, then restore the L model that validated best."""
    X, U, Xdot, Y = data
    y_scale, y_active = output_residual_scale(Y)
    epochs, lr = hparams["epochs"], hparams["learning_rate"]
    weights = {source: hparams[f"lam_{source}"] for source in SOURCES}

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr / 20)

    def data_loss(x, u, xdot, y, source, Xi=None):
        xdot_hat, y_hat = model.dynamics_and_output(x, u, source, Xi)
        residual = (y_hat - y) / y_scale
        return (nn.functional.mse_loss(xdot_hat, xdot)
                + hparams["lambda_output"] * torch.mean(residual[:, y_active] ** 2))

    best_val, best_state, best_step = float("inf"), None, None
    for epoch in range(epochs):
        if epoch in hparams["grid_update_at"]:
            model.H.update_grid(X)
            model.J.update_grid(X)

        idx = torch.randperm(X.shape[0])[:hparams["batch_size"]]
        batch = [a[idx] for a in (X, U, Xdot, Y)]
        Xi = model.fit_all_xi(batch[0])
        losses = {source: data_loss(*batch, source, Xi) for source in SOURCES}
        l1 = sum(b.Lambda.abs().sum() for b in model.blocks().values())
        coupling = sum(((b.Lambda - Xi[k]) ** 2).sum() for k, b in model.blocks().items())
        loss = (sum(weights[source] * losses[source] for source in SOURCES)
                + hparams["lam1"] * l1 + hparams["lam2"] * coupling)
        if hparams["lam_reg"] > 0:
            loss = loss + hparams["lam_reg"] * (model.H.edge_l1(batch[0]) + model.J.edge_l1(batch[0]))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        learning_rate = optimizer.param_groups[0]["lr"]  # the one used in this step
        scheduler.step()

        step = epoch + 1
        if report is not None:
            report(loss.item(), step, epochs, learning_rate)

        if epoch % hparams["val_every"] == 0 or step == epochs:
            val = data_loss(*val_data, "L").item()
            if val < best_val:
                best_val, best_step = val, step
                best_state = copy.deepcopy(model.state_dict())
        if step % hparams["log_every"] == 0 or step in (1, epochs):
            print(f"step {step:>5}/{epochs}  loss {loss.item():.3e}  "
                  f"L model: train {losses['L'].item():.3e}, validation {val:.3e}")

    if best_state is None:
        raise RuntimeError("Training diverged: the validation loss was never finite.")
    model.load_state_dict(best_state)
    print(f"Restored the best model on validation: step {best_step}, loss {best_val:.3e}")


def train(train_data, hparams, track="ios", report=None):
    if track != "ios":
        raise ValueError(
            "PHNN-SINDy-KAN learns from measured states, which the input-output track does "
            "not provide. Choose the input-state-output track."
        )
    check_hparams(hparams)

    samples = [train_data[i] for i in range(len(train_data))]
    time = samples[0]["time"].double()
    dt = float((time[-1] - time[0]) / (len(time) - 1))
    train_runs, val_runs = split_runs(len(samples), hparams["val_fraction"], hparams["seed"])
    print(f"{len(train_runs)} training and {len(val_runs)} validation trajectories, dt = {dt:.6g}")

    raw, raw_val = (regression_data([samples[i] for i in runs], dt, hparams["sg_window"],
                                    hparams["sg_polyorder"]) for runs in (train_runs, val_runs))
    X, U, Xdot, _ = raw
    scales = Normalization.fit(X, U, Xdot)
    data, val_data = scales.transform(*raw), scales.transform(*raw_val)

    n, m = X.shape[1], U.shape[1]
    B_known = hparams["B_known"]
    if B_known is not None and np.shape(B_known) != (n, m):
        raise ValueError(f"B_known must have {n} rows and {m} columns, got shape {np.shape(B_known)}")
    lo, hi = data[0].min().item(), data[0].max().item()
    pad = hparams["grid_pad"] * (hi - lo)

    with float64_default(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(hparams["seed"])
        model = PHNNSindyKAN(
            n, m, hparams["lib_H"], hparams["lib_J"], hparams["grid"], hparams["k"],
            grid_range=[lo - pad, hi + pad], d=scales.d.tolist(), su=scales.su.tolist(),
            tau=scales.tau, dt=dt, B_known=B_known,
        )
        fit(model.model, data, val_data, hparams, report)
    return model.eval()
