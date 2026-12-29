# ==========================================================================================
# PYTORCH DATASET FOR H5 TRAJECTORIES
# ==========================================================================================

from torch.utils.data import Dataset

from pathlib import Path
from typing import Union, Optional, Callable, Dict

import torch
from phgen.io.dataset_reader import DatasetReader


class H5TrajectoryDataset(Dataset):
    """
    PyTorch Dataset that wraps an H5 file produced by DatasetWriter.

    Each sample corresponds to one run (trajectory). The dataset extracts 
    the state trajectory and optionally inputs/outputs.

    The H5 structure per run is:
        run_XXXXX/
            t           : (T,) time points
            states      : (T, n_states) state trajectory
            inputs      : (T. n_inputs) input trajectory (optional)
            outputs     : (T, n_outputs) output trajectory (optional)
            ... (other keys)

    Args:
        h5_path: Path to the .h5 file
        state_key: Key in the run group for state data (default: "states")
        input_key: Key for input data, or None to exclude (default: None)
        output_ley: Key for output data, or None to exclude (default: None)
        time_key: Key for time data, or None to exclude (default: "t")
        transform: Optional transform to apply to states
        filter_success: Only include successful runs (default: True)
        init_steps: Number of initial steps to use as context/initial condition.
                    If 1, returns single state. If >1, returns a history window.
        hamiltonian_key: Key for the reference Hamiltonian, or None to exclude (default: None).
                    Only the evaluator sets it, so training code never sees it.
    """

    def __init__(
        self, 
        h5_path: Union[str, Path],
        state_key: str = "x",
        input_key: Optional[str] = None,
        output_key: Optional[str] = None,
        time_key: Optional[str] = "t",
        transform: Optional[Callable] = None,
        filter_success: bool = True,
        init_steps: int = 1,
        hamiltonian_key: Optional[str] = None,
    ):
        self.h5_path = h5_path
        self.state_key = state_key
        self.input_key = input_key
        self.output_key = output_key
        self.time_key = time_key
        self.transform = transform
        self.init_steps = init_steps
        self.hamiltonian_key = hamiltonian_key

        # Open reader to get metadata (close after indexing)
        with DatasetReader(self.h5_path) as reader:
            manifest = reader.manifest()
            self.data_id = reader.data_id
            all_run_ids = reader.run_ids()

            # Filter successful runs if requested
            if filter_success:
                self.run_ids = [
                    m["run_id"] for m in manifest if m["success"]
                ]
            else:
                self.run_ids = all_run_ids

            # Read first run to get shapes
            if len(self.run_ids) == 0:
                raise ValueError("No runs found in H5 file (after filtering).")

            sample_run = reader.read_run(self.run_ids[0])
            self.state_dim = sample_run[state_key].shape[1]
            self.trajectory_length = sample_run[state_key].shape[0]
            self.state_names = sample_run.get("state_names", [f"s{i}" for i in range(self.state_dim)])

            # Determine input/output dims if present
            self.input_dim = None
            self.output_dim = None
            if input_key and input_key in sample_run:
                self.input_dim = sample_run[input_key].shape[1]
            if output_key and output_key in sample_run:
                self.output_dim = sample_run[output_key].shape[1]

        print(f"H5TrajectoryDataset loaded:")
        print(f"    Total runs: {len(self.run_ids)}")
        print(f"    Trajectory length: {self.trajectory_length}")
        print(f"    State dim: {self.state_dim}")
        print(f"    Input dim: {self.input_dim}")
        print(f"    Output dim: {self.output_dim}")
        print(f"    Init steps: {self.init_steps}")
        print(f"    State names: {self.state_names}")

    def __len__(self) -> int:
        return len(self.run_ids)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Returns a dictionary with:
            - "trajectory": full state trajectory (T, state_dim)
            - "initial_condition": initial state(s) for recursive inference
            - "time": time points (T,)
            - "inputs": input trajectory if available (T, input_dim)
            - "outputs": output trajectory if available (T, output_dim)
            - "run_id": run identifier
            - "params": simulation parameters dict
        """
        run_id = self.run_ids[idx]

        with DatasetReader(self.h5_path) as reader:
            run_data = reader.read_run(run_id)

        # Extract state trajectory
        states = torch.from_numpy(run_data[self.state_key]).float()  # (T, state_dim)

        # Extract initial condition
        if self.init_steps == 1:
            init_cond = states[0]  # (state_dim,)
        else:
            init_cond = states[:self.init_steps]  # (init_steps, state_dim)

        result = {
            "trajectory": states,
            "initial_condition": init_cond,
            "run_id": run_id,
            "params": run_data.get("params", {}),
            "state_names": run_data.get("state_names", [])
        }

        # Time
        if self.time_key and self.time_key in run_data:
            result["time"] = torch.from_numpy(run_data[self.time_key]).float()
        
        # Inputs
        if self.input_key and self.input_key in run_data:
            result["inputs"] = torch.from_numpy(run_data[self.input_key]).float()

        # Outputs
        if self.output_key and self.output_key in run_data:
            result["outputs"] = torch.from_numpy(run_data[self.output_key]).float()
        
        # Reference Hamiltonian, returned under its own key
        if self.hamiltonian_key and self.hamiltonian_key in run_data:
            result[self.hamiltonian_key] = torch.from_numpy(run_data[self.hamiltonian_key]).float()

        if self.transform:
            result["trajectory"] = self.transform(result["trajectory"])

        return result