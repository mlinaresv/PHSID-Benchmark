"""Convenience reader for datasets produced by DatasetWriter.

Kept intentionally lightweight (thin wrapper around h5py) so that consuming
the data later -- e.g. building a PyTorch Dataset -- doesn't require pulling
in the whole `phgen` package, just h5py + json.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


def _decode(value):
    """h5py may return variable-length strings as bytes; normalize to str."""
    return value.decode("utf-8") if isinstance(value, bytes) else value


class DatasetReader:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = h5py.File(self.path, "r")

    @property
    def n_runs(self) -> int:
        return sum(1 for k in self._file.keys() if k.startswith("run_"))

    @property
    def data_id(self) -> str | None:
        """See phgen.generate.dataset_id. None in files written before it existed."""
        value = self._file.attrs.get("data_id")
        return None if value is None else _decode(value)

    def run_ids(self) -> list[int]:
        return sorted(
            int(k.split("_")[1]) for k in self._file.keys() if k.startswith("run_")
        )

    def manifest(self) -> list[dict]:
        """Returns the fast-filter manifest as a list of plain dicts."""
        if "manifest" not in self._file:
            raise KeyError("No manifest found; was close() called on the writer?")
        m = self._file["manifest"]
        rows = []
        for run_id, success, system_name, params_json in zip(
            m["run_id"][:], m["success"][:], m["system_name"][:], m["params_json"][:]
        ):
            rows.append(
                {
                    "run_id": int(run_id),
                    "success": bool(success),
                    "system_name": _decode(system_name),
                    "params": json.loads(_decode(params_json)),
                }
            )
        return rows

    def read_run(self, run_id: int) -> dict:
        grp = self._file[f"run_{run_id:05d}"]
        data = {key: grp[key][:] for key in grp.keys()}
        data["params"] = json.loads(_decode(grp.attrs["params"]))
        data["system_name"] = _decode(grp.attrs["system_name"])
        data["state_names"] = [_decode(s) for s in grp.attrs["state_names"]]
        data["input_names"] = [_decode(s) for s in grp.attrs["input_names"]]
        data["output_names"] = [_decode(s) for s in grp.attrs["output_names"]]
        data["success"] = bool(grp.attrs["success"])
        data["message"] = _decode(grp.attrs["message"])
        return data

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "DatasetReader":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
