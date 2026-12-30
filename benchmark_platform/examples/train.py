"""Example submission: a small port-Hamiltonian neural network.

Upload it in the app together with examples/hparams.yaml. It works on both tracks.

Summary:
    Model:    dx/dt = (J - R) grad H(x) + G u,  y = G^T grad H(x)
    Learns:   constant matrices J, R and G; H is quadratic plus a small network, lowest at x = 0
    Data:     random short windows of the trajectories
    Loss:     error of the simulated outputs, and also of the states on the input-state-output track
    Training: Adam with a cosine learning rate

J is skew-symmetric and R positive semidefinite. On the input-output track, a network
estimates the state at the start of a window from the past inputs and outputs.
"""

import torch
from torch import nn


class PHNN(nn.Module):
    # Samples of (u, y) that the evaluator passes to initial_state().
    WINDOW = 100

    def __init__(self, state_dim, io_dim, hidden, dt):
        super().__init__()
        self.state_dim = state_dim
        self.dt = dt
        self.J_raw = nn.Parameter(0.1 * torch.randn(state_dim, state_dim))
        self.R_raw = nn.Parameter(0.1 * torch.randn(state_dim, state_dim))
        self.G_raw = nn.Parameter(0.5 * torch.randn(state_dim, io_dim))
        self.H_quad = nn.Parameter(torch.eye(state_dim))
        self.H_net = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        # Estimates the latent state on the input-output track.
        self.encoder = nn.Sequential(
            nn.Linear(2 * io_dim * self.WINDOW, 64), nn.Tanh(), nn.Linear(64, state_dim)
        )

    def hamiltonian(self, x):
        features = self.H_net(x) - self.H_net(torch.zeros_like(x))
        return 0.5 * ((x @ self.H_quad) ** 2).sum(-1) + 0.5 * (features ** 2).sum(-1)

    def grad_H(self, x):
        with torch.enable_grad():
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            H = self.hamiltonian(x).sum()
            return torch.autograd.grad(H, x, create_graph=self.training)[0]

    def R(self, x):
        return (self.R_raw @ self.R_raw.T).expand(x.shape[0], -1, -1)

    def G(self, x):
        return self.G_raw.expand(x.shape[0], -1, -1)

    def output(self, x, u):
        return self.grad_H(x) @ self.G_raw

    def initial_state(self, u, y):
        return self.encoder(torch.cat([u, y], dim=-1).flatten(1))

    def _dxdt(self, x, u):
        A = (self.J_raw - self.J_raw.T) - self.R_raw @ self.R_raw.T
        return self.grad_H(x) @ A.T + u @ self.G_raw.T

    def forward(self, x, u):
        """One midpoint step, with the input held constant."""
        x_mid = x + 0.5 * self.dt * self._dxdt(x, u)
        return x + self.dt * self._dxdt(x_mid, u)


def windows(series, runs, starts, length):
    """Cut one window of `length` samples per (run, start) pair: (B, length, dim)."""
    return series[runs[:, None], starts[:, None] + torch.arange(length)]


def train(train_data, hparams, track="ios", report=None):
    torch.manual_seed(hparams["seed"])
    total_steps = hparams["steps"]
    horizon = hparams["rollout_steps"]

    samples = [train_data[i] for i in range(len(train_data))]
    u = torch.stack([s["inputs"] for s in samples])      # (runs, time, m)
    y = torch.stack([s["outputs"] for s in samples])     # (runs, time, p)
    dt = float(samples[0]["time"][1] - samples[0]["time"][0])
    x = torch.stack([s["trajectory"] for s in samples]) if track == "ios" else None

    model = PHNN(
        state_dim=x.shape[-1] if track == "ios" else hparams["latent_dim"],
        io_dim=u.shape[-1],
        hidden=hparams["hidden"],
        dt=dt,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=hparams["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)

    # Index of the first sample of a rollout: the input-output track needs a full
    # window of past inputs and outputs to estimate the state there.
    first = 0 if track == "ios" else model.WINDOW - 1
    y_var = y.var()
    x_var = x.flatten(0, 1).var(0) if track == "ios" else None

    model.train()
    for step in range(1, total_steps + 1):
        runs = torch.randint(len(samples), (hparams["batch_size"],))
        starts = torch.randint(first, u.shape[1] - horizon, (hparams["batch_size"],))
        u_seq = windows(u, runs, starts, horizon + 1)
        y_seq = windows(y, runs, starts, horizon + 1)

        if track == "ios":
            x_seq = windows(x, runs, starts, horizon + 1)
            state = x_seq[:, 0]
        else:
            past = starts - first
            state = model.initial_state(windows(u, runs, past, model.WINDOW),
                                        windows(y, runs, past, model.WINDOW))

        loss = 0.0
        for k in range(horizon):
            state = model(state, u_seq[:, k])
            y_hat = model.output(state, u_seq[:, k + 1])
            loss = loss + ((y_hat - y_seq[:, k + 1]) ** 2).mean() / y_var
            if track == "ios":
                loss = loss + ((state - x_seq[:, k + 1]) ** 2 / x_var).mean()
        loss = loss / horizon

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        learning_rate = optimizer.param_groups[0]["lr"]  # the one used in this step
        scheduler.step()

        # Tell the app about this optimizer step: loss, percentage and learning rate.
        if report is not None:
            report(loss.item(), step, total_steps, learning_rate)
        if step % hparams["log_every"] == 0 or step == 1:
            print(f"step {step:>5}/{total_steps}  loss {loss.item():.6f}")

    return model
