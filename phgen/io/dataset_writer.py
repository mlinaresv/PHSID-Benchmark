"""Persists generated trajectories to a single HDF5 file.

Layout:

    /                                  (root, file-level attrs: created_at, phgen_version,
                                        data_id: identifies the generating config)
    /run_00000/                        (one group per simulated instance)
        attrs: system_name, params (JSON string), state_names, input_names,
               output_names, x0, success, message, run_id
        t                (T,)
        x                (T, n)
        x_dot            (T, n)
        u                (T, m)
        y                (T, m)
        dH               (T, n)
        H                (T,)
        power_residual   (T,)
    /run_00001/
        ...
    /manifest                          (structured summary, one row per run)
        run_id, system_name, success, params (JSON string) -- for fast
        filtering without opening every group.

Using HDF5 (via h5py) keeps random access to individual runs cheap without
loading the whole dataset into memory, which matters once you have thousands
of trajectories.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from phgen.simulation.simulator import TrajectoryResult
import phgen


class DatasetWriter:
    def __init__(self, path: str | Path, mode: str = "w", data_id: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(self.path, mode)
        if mode == "w" or "created_at" not in self._file.attrs:
            self._file.attrs["created_at"] = datetime.now(timezone.utc).isoformat()
            self._file.attrs["phgen_version"] = phgen.__version__
            if data_id is not None:
                self._file.attrs["data_id"] = data_id
        self._manifest_rows: list[dict] = []
        self._n_written = self._count_existing_runs()

    def _count_existing_runs(self) -> int:
        return sum(1 for k in self._file.keys() if k.startswith("run_"))

    def write_run(self, result: TrajectoryResult, run_id: int | None = None) -> str:
        if run_id is None:
            run_id = self._n_written
        group_name = f"run_{run_id:05d}"
        if group_name in self._file:
            del self._file[group_name]
        grp = self._file.create_group(group_name)

        grp.create_dataset("t", data=result.t, compression="gzip")
        grp.create_dataset("x", data=result.x, compression="gzip")
        grp.create_dataset("x_dot", data=result.x_dot, compression="gzip")
        grp.create_dataset("u", data=result.u, compression="gzip")
        grp.create_dataset("y", data=result.y, compression="gzip")
        grp.create_dataset("dH", data=result.dH, compression="gzip")
        grp.create_dataset("H", data=result.H, compression="gzip")
        grp.create_dataset(
            "power_residual", data=result.power_residual, compression="gzip"
        )

        meta = result.metadata
        params_json = json.dumps(meta.params)
        grp.attrs["run_id"] = run_id
        grp.attrs["system_name"] = meta.name
        grp.attrs["params"] = params_json
        grp.attrs["state_names"] = list(meta.state_names)
        grp.attrs["input_names"] = list(meta.input_names)
        grp.attrs["output_names"] = list(meta.output_names)
        grp.attrs["x0"] = result.x[0]
        grp.attrs["success"] = bool(result.success)
        grp.attrs["message"] = result.message

        self._manifest_rows.append(
            {
                "run_id": run_id,
                "system_name": meta.name,
                "success": bool(result.success),
                "params": params_json,
            }
        )
        self._n_written += 1
        return group_name

    def write_manifest(self) -> None:
        """Writes/overwrites a compact manifest table for fast filtering
        without opening every run group. Call once after all runs are written
        (or periodically for very large datasets)."""
        if "manifest" in self._file:
            del self._file["manifest"]
        manifest_grp = self._file.create_group("manifest")
        run_ids = np.array([r["run_id"] for r in self._manifest_rows])
        success = np.array([r["success"] for r in self._manifest_rows])
        system_names = [r["system_name"] for r in self._manifest_rows]
        params_json = [r["params"] for r in self._manifest_rows]

        str_dtype = h5py.string_dtype(encoding="utf-8")
        manifest_grp.create_dataset("run_id", data=run_ids)
        manifest_grp.create_dataset("success", data=success)
        manifest_grp.create_dataset("system_name", data=system_names, dtype=str_dtype)
        manifest_grp.create_dataset("params_json", data=params_json, dtype=str_dtype)

    def close(self) -> None:
        self.write_manifest()
        self._file.close()

    def __enter__(self) -> "DatasetWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
