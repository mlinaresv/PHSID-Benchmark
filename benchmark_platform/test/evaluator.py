"""
Evaluator for physical trajectory / port-Hamiltonian models
-----------------------------------------------------------
 
Metrics (see evaluate_model):
    sim_rmse               Simulation RMSE of the free-run output     (IO track only)
    passivity_violation    PV, simulated from rest                    (both tracks)
    power_balance_residual PBR                                        (both tracks)
    state_rmse             RMSE_x, state trajectory error             (IOS track only)
    hamiltonian_error      E_H                                        (IOS track only)
 
Model contract (what the user's nn.Module must provide)
-------------------------------------------------------
    model(x, u) -> x_next              one step, x: (B, n), u: (B, m)
Optional, needed by some metrics (a metric whose requirements are missing is
reported as null):
    model.output(x, u) -> y            (B, p)   -- OR -- model.G(x) -> (B, n, p),
                                       in which case y = G(x)^T grad H(x)
    model.hamiltonian(x) -> H          (B,) or (B, 1)
    model.R(x) -> R                    (B, n, n), symmetric positive semidefinite
    model.initial_state(u, y) -> x     IO track: the state at the last sample of an
                                       initial window of measured inputs (B, W, m)
                                       and outputs (B, W, p), with W = IO_WINDOW
                                       (default: zeros of size model.state_dim)
    model.rest_state                   minimum-energy state used for the passivity
                                       test (default: zeros)
 
Assumptions about H5TrajectoryDataset samples (adapt the keys if needed):
    "initial_condition", "trajectory", "inputs", "outputs", "run_id",
    optionally "t" (time vector) and the reference Hamiltonian under `hamiltonian_key`.
 
Time alignment: step k maps (x_k, u_k) -> x_{k+1}, with u_k held over the step.
The predicted x_{k+1} and y_{k+1} = output(x_{k+1}, u_{k+1}) are compared to sample
k+1. dH/dt is (H(x_{k+1}) - H(x_k)) / dt, and the power terms are averaged over the
two ends of the step, (x_k, u_k) and (x_{k+1}, u_k). The rollout starts at sample 0
on the IOS track, and at the last sample of the initial window on the IO track.
"""
 
import json
import numpy as np
from pathlib import Path
from typing import Dict, Union, Optional, Any
 
import torch
 
from benchmark_platform.paths import BENCHMARK_VERSION
from benchmark_platform.test.dataset import H5TrajectoryDataset
 
TRACKS = ("io", "ios")
EPS = 1e-8
# Samples of (u, y) given to model.initial_state on the IO track. 50 is too few for the
# pendulum: over 0.5 s, two different angles can explain the same outputs.
IO_WINDOW = 100
 
 
# ============================================================================
# METRICS (numpy)
# ============================================================================
 
def simulation_rmse(y_hat: np.ndarray, y: np.ndarray) -> float:
    """sqrt( 1/|I| sum_k ||y_k - y_hat_k||_2^2 ) over all (trajectory, time) samples."""
    return float(np.sqrt(np.mean(np.sum((y - y_hat) ** 2, axis=-1))))
 
 
def passivity_violation(power: np.ndarray, dt: float, eps: float = EPS) -> Dict[str, float]:
    """
    PV = max_t [ -int_0^t u^T y_hat ]_+  /  int_0^T |u^T y_hat|
 
    power: (N, T) array of u_k^T y_hat_k for runs started from rest.
    Returns the mean over trajectories ('pv') and the worst trajectory ('pv_max').
    """
    energy = np.cumsum(power, axis=1) * dt                         # int_0^t u^T y
    num = np.maximum(np.max(-energy, axis=1), 0.0)                 # [.]_+ of the max
    den = np.sum(np.abs(power), axis=1) * dt + eps
    pv = num / den
    return {"pv": float(np.mean(pv)), "pv_max": float(np.max(pv))}
 
 
def power_balance_residual(dHdt, power, diss, eps: float = EPS) -> float:
    """
    PBR = mean|dH/dt - u^T y_hat + gradH^T R gradH|
          / ( mean(|u^T y_hat| + gradH^T R gradH) + eps )
    All inputs are arrays over the N evaluation samples.
    """
    num = np.mean(np.abs(dHdt - power + diss))
    den = np.mean(np.abs(power) + diss) + eps
    return float(num / den)
 
 
def state_rmse(x_hat: np.ndarray, x: np.ndarray) -> float:
    """sqrt( 1/N sum_k ||x_k - x_hat_k||_2^2 )."""
    return float(np.sqrt(np.mean(np.sum((x - x_hat) ** 2, axis=-1))))
 
 
def hamiltonian_error(H_hat: np.ndarray, H: np.ndarray, remove_offset: bool = True) -> float:
    """sqrt( 1/N sum_k (H(x_k) - H_hat(x_k))^2 ). The learned Hamiltonian is only
    identifiable up to a constant; remove_offset=True subtracts the mean difference."""
    diff = H - H_hat
    if remove_offset:
        diff = diff - np.mean(diff)
    return float(np.sqrt(np.mean(diff ** 2)))
 
 
# ============================================================================
# MODEL HELPERS
# ============================================================================
 
def _has_ph(model) -> bool:
    return hasattr(model, "hamiltonian") and hasattr(model, "R")
 
 
def _can_output(model) -> bool:
    return hasattr(model, "output") or (hasattr(model, "hamiltonian") and hasattr(model, "G"))
 
 
def _grad_H(model, x: torch.Tensor) -> torch.Tensor:
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        H = model.hamiltonian(x).reshape(-1)
        grad = torch.autograd.grad(H.sum(), x)[0]
    return grad.detach()
 
 
def _output(model, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "output"):
        with torch.enable_grad():   # the model may use autograd internally
            return model.output(x.detach(), u).detach()
    grad = _grad_H(model, x)
    with torch.no_grad():
        return torch.einsum("bij,bi->bj", model.G(x), grad)   # y = G^T gradH
 
 
def _hamiltonian(model, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model.hamiltonian(x).reshape(-1)
 
 
def _dissipation(model, x: torch.Tensor) -> torch.Tensor:
    """gradH^T R gradH."""
    grad = _grad_H(model, x)
    with torch.no_grad():
        return torch.einsum("bi,bij,bj->b", grad, model.R(x), grad)
 
 
def _initial_state(model, samples, window: int, default_dim: int, device) -> torch.Tensor:
    if hasattr(model, "initial_state"):
        u, y = (torch.stack([torch.as_tensor(s[k][:window], dtype=torch.float32)
                             for s in samples]).to(device) for k in ("inputs", "outputs"))
        with torch.enable_grad():
            return model.initial_state(u, y).detach().to(device)
    dim = getattr(model, "state_dim", default_dim)
    return torch.zeros(len(samples), dim, device=device)
 
 
def _rest_state(model, x0: torch.Tensor) -> torch.Tensor:
    if hasattr(model, "rest_state"):
        rest = torch.as_tensor(model.rest_state, dtype=torch.float32, device=x0.device)
        return rest.reshape(1, -1).expand(x0.shape[0], -1).contiguous()
    return torch.zeros_like(x0)
 
 
def _rollout(model, x0: torch.Tensor, u: torch.Tensor):
    """Free-run simulation. Returns (pre-step states, post-step states), each (B, T, n)."""
    pre, post, x = [], [], x0
    with torch.enable_grad():   # the model may use autograd internally
        for k in range(u.shape[1]):
            pre.append(x)
            x = model(x.detach(), u[:, k]).detach()   # drop each step's graph
            post.append(x)
    return torch.stack(pre, 1), torch.stack(post, 1)
 
 
def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1, t.shape[-1])
 
 
def _infer_dt(dataset, dt: Optional[float]) -> float:
    if dt is not None:
        return float(dt)
    t = dataset[0].get("time", None)
    if t is not None:
        t = np.asarray(t).reshape(-1)
        if t.size > 1:
            return float(t[1] - t[0])
    print("  [warning] could not infer dt from the dataset; using dt = 1.0")
    return 1.0
 
 
# ============================================================================
# EVALUATION
# ============================================================================
 
def evaluate_model(
    model,
    test_data_path: Union[str, Path],
    track: str = "ios",
    num_steps: Optional[int] = None,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
    output_dir: Optional[Union[str, Path]] = None,
    save_predictions: bool = False,
    predictions_dir: Optional[Union[str, Path]] = None,
    submission_id: Optional[str] = None,
    train_data_id: Optional[str] = None,
    submitted_at: Optional[str] = None,
    dt: Optional[float] = None,
    state_key: str = "x",
    input_key: Optional[str] = "u",
    output_key: Optional[str] = "y",
    time_key: Optional[str] = "t",
    hamiltonian_key: str = "H",
    hamiltonian_remove_offset: bool = True,
    init_steps: int = 1,
    filter_success: bool = True,
) -> Dict[str, Any]:
    """
    Evaluate `model` on the H5 test set and compute the benchmark metrics.
 
    track: "io"  -> latent initial state estimated from the first IO_WINDOW samples of
                    (u, y), which are not scored. No access to reference states.
                    Reports sim_rmse, passivity_violation, power_balance_residual.
           "ios" -> simulation starts from the reference initial state.
                    Reports passivity_violation, power_balance_residual,
                    state_rmse, hamiltonian_error.
    train_data_id: identifies the training set, saved with the results.
    submitted_at: when the run was submitted (ISO 8601, UTC), saved with the results.
    dt: sampling time. None = inferred from the dataset's time vector.
    """
    if track not in TRACKS:
        raise ValueError(f"track must be one of {TRACKS}, got '{track}'")
    if init_steps != 1:
        raise ValueError("Only init_steps=1 is supported by the benchmark evaluator.")
 
    device = device or torch.device("cpu")
    model = model.to(device).eval()
 
    print(f"\nLoading H5 dataset from: {test_data_path}")
    dataset = H5TrajectoryDataset(
        h5_path=test_data_path,
        state_key=state_key,
        input_key=input_key,
        output_key=output_key,
        time_key=time_key,
        filter_success=filter_success,
        init_steps=init_steps,
        hamiltonian_key=hamiltonian_key,
    )
 
    N, T, D = len(dataset), dataset.trajectory_length, dataset.state_dim
    # First scored sample; the rollout starts one sample earlier.
    first = IO_WINDOW if track == "io" else init_steps
    if first >= T:
        raise ValueError(f"Trajectories have {T} samples; the {track} track needs more than {first}.")
    num_steps = min(num_steps or T, T - first)
    dt = _infer_dt(dataset, dt)
    has_ph, can_out = _has_ph(model), _can_output(model)
 
    print(f"  Track: {track} | trajectories: {N} | steps: {num_steps} | dt: {dt}")
    if not has_ph:
        print("  [warning] model has no hamiltonian()/R(): PV, PBR and Hamiltonian error unavailable")
    if not can_out:
        print("  [warning] model has no output() or G(): outputs unavailable")
    if track == "io" and not hasattr(model, "initial_state"):
        print("  [warning] model has no initial_state(u, y): the rollout starts from zeros")
 
    acc = {k: [] for k in ["x_hat", "x", "y_hat", "y", "H_hat", "H",
                           "power_rest", "power", "dHdt", "diss", "run_ids"]}
    missing = set()
 
    for start in range(0, N, batch_size):
        samples = [dataset[i] for i in range(start, min(start + batch_size, N))]
        B = len(samples)
        sl = slice(first, first + num_steps)
        sl_in = slice(first - 1, first - 1 + num_steps)
 
        # u drives the steps (x_k, u_k) -> x_{k+1}; u_post belongs to the predicted x_{k+1}.
        u = torch.stack([torch.as_tensor(s["inputs"][sl_in], dtype=torch.float32) for s in samples]).to(device)
        u_post = torch.stack([torch.as_tensor(s["inputs"][sl], dtype=torch.float32) for s in samples]).to(device)
        acc["run_ids"] += [s["run_id"] for s in samples]
 
        # Initial state depends on the track
        if track == "ios":
            x0 = torch.stack([torch.as_tensor(s["initial_condition"], dtype=torch.float32)
                              for s in samples]).reshape(B, -1).to(device)
        else:
            x0 = _initial_state(model, samples, first, D, device)

        acc["x"].append(torch.stack([torch.as_tensor(s["trajectory"][sl], dtype=torch.float32)
                                         for s in samples]).numpy())
 
        pre, post = _rollout(model, x0, u)
        acc["x_hat"].append(post.cpu().numpy())
 
        # Outputs
        if can_out:
            y_hat = _output(model, _flat(post), _flat(u_post)).reshape(B, num_steps, -1)
            acc["y_hat"].append(y_hat.cpu().numpy())
        if all("outputs" in s for s in samples):
            acc["y"].append(torch.stack([torch.as_tensor(s["outputs"][sl], dtype=torch.float32)
                                         for s in samples]).numpy())
 
        if has_ph and can_out:
            # --- Passivity: simulate from rest with the test inputs
            #     (trajectories without input supply no power and say nothing about passivity)
            driven = (u != 0).any(-1).any(-1)
            if driven.any():
                u_r = u[driven]
                pre_r, _ = _rollout(model, _rest_state(model, x0[driven]), u_r)
                y_r = _output(model, _flat(pre_r), _flat(u_r))
                acc["power_rest"].append((_flat(u_r) * y_r).sum(-1).reshape(-1, num_steps).cpu().numpy())
 
            # --- Power balance on the test-trajectory rollout
            #     (power terms averaged over both ends of the step: second order in dt)
            y_pre = _output(model, _flat(pre), _flat(u))
            y_end = _output(model, _flat(post), _flat(u))
            power = (_flat(u) * (y_pre + y_end) / 2).sum(-1)
            diss = (_dissipation(model, _flat(pre)) + _dissipation(model, _flat(post))) / 2
            H_pre = _hamiltonian(model, _flat(pre))
            H_post = _hamiltonian(model, _flat(post))
            acc["power"].append(power.cpu().numpy())
            acc["diss"].append(diss.cpu().numpy())
            acc["dHdt"].append(((H_post - H_pre) / dt).cpu().numpy())
 
            if track == "ios":
                acc["H_hat"].append(H_post.reshape(B, num_steps).cpu().numpy())
                if all(hamiltonian_key in s for s in samples):
                    acc["H"].append(torch.stack([torch.as_tensor(s[hamiltonian_key][sl], dtype=torch.float32)
                                                 for s in samples]).numpy())
 
        print(f"    Processed {min(start + batch_size, N)}/{N} trajectories")
 
    cat = lambda k, ax=0: np.concatenate(acc[k], axis=ax) if acc[k] else None
 
    # ------------------------------------------------------------------ metrics
    metrics = {
        "sim_rmse": None,
        "passivity_violation": None,
        "power_balance_residual": None,
        "state_rmse": None,
        "hamiltonian_error": None,
    }
 
    if cat("y_hat") is not None and cat("y") is not None:
        metrics["sim_rmse"] = simulation_rmse(cat("y_hat"), cat("y"))
    else:
        print("  [warning] Simulation RMSE needs model outputs and reference outputs ('outputs')")
 
    if cat("power_rest") is not None:
        pv = passivity_violation(cat("power_rest"), dt)
        metrics["passivity_violation"] = pv["pv"]
    if cat("dHdt") is not None:
        metrics["power_balance_residual"] = power_balance_residual(
            cat("dHdt"), cat("power"), cat("diss"))
        
    if track == "ios":
        metrics["state_rmse"] = state_rmse(cat("x_hat"), cat("x"))
        if cat("H_hat") is not None and cat("H") is not None:
            metrics["hamiltonian_error"] = hamiltonian_error(
                cat("H_hat"), cat("H"), remove_offset=hamiltonian_remove_offset)
        else:
            print(f"  [warning] Hamiltonian error needs model.hamiltonian() and the reference "
                  f"Hamiltonian under sample['{hamiltonian_key}']")
 
    # Inf and NaN are not valid JSON: store null and flag the run instead.
    bad = [k for k, v in metrics.items() if v is not None and not np.isfinite(v)]
    diverged = bool(bad) or not np.isfinite(cat("x_hat")).all()
    metrics.update(dict.fromkeys(bad))
    if diverged:
        print("  [warning] the model diverged: non-finite metrics are reported as null")
 
    print(f"\n{'=' * 60}\nEVALUATION RESULTS ({'input-output' if track == 'io' else 'input-state-output'})\n{'=' * 60}")
    labels = {
        "sim_rmse": "Simulation RMSE",
        "passivity_violation": "Passivity violation (PV)",
        "power_balance_residual": "Power balance residual",
        "state_rmse": "State trajectory RMSE",
        "hamiltonian_error": "Hamiltonian error",
    }
    for k, label in labels.items():
        v = metrics[k]
        print(f"{label:<32}: {'n/a' if v is None else f'{v:.6f}'}")
    print("=" * 60)
 
    # ------------------------------------------------------------------ saving
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = output_dir / "evaluation_results.json"
 
        results = {}
        if metrics_path.exists():
            with open(metrics_path, "r") as f:
                try:
                    # Older files may contain Infinity/NaN; read them as null.
                    results = json.load(f, parse_constant=lambda _: None)
                except json.JSONDecodeError:
                    results = {}
 
        existing = [int(k.split("_")[-1]) for k in results
                    if k.startswith("run_") and k.split("_")[-1].isdigit()]
        run_id = f"run_{max(existing, default=0) + 1}"
 
        results[run_id] = {
            "system": Path(test_data_path).resolve().parts[-3],
            "track": track,
            "submission_id": submission_id,
            "submitted_at": submitted_at,
            "diverged": diverged,
            "metrics": metrics,
            "metadata": {
                "test_data": str(test_data_path),
                "benchmark_version": BENCHMARK_VERSION,
                "test_data_id": dataset.data_id,
                "train_data_id": train_data_id,
                "num_steps": num_steps,
                "batch_size": batch_size,
                "dt": dt,
                "device": str(device),
                "init_steps": first,
                "filter_success": filter_success,
                "n_trajectories": N,
                "state_dim": D,
                "trajectory_length": T,
                "state_names": dataset.state_names,
            },
        }
        with open(metrics_path, "w") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        print(f"\nMetrics saved to: {metrics_path}  (as {run_id})")
 
        if save_predictions:
            arrays = {"run_ids": np.array(acc["run_ids"])}
            for k in ("x_hat", "x", "y_hat", "y"):
                if cat(k) is not None:
                    arrays[k] = cat(k)
            # The arrays include the reference test data.
            predictions_path = Path(predictions_dir or output_dir) / "predictions.npz"
            predictions_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(predictions_path, **arrays)
            print(f"Predictions saved to: {predictions_path}")
 
    return {"metrics": metrics, "track": track, "diverged": diverged, "data_id": dataset.data_id}
