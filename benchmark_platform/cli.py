"""The phs-benchmark command."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from benchmark_platform import paths


def _generate(folder: str, split: str) -> str:
    """Write one dataset. The file only gets its name once it is complete."""
    from phgen.generate import generate_dataset

    target = paths.data_path(folder, split)
    partial = target.with_name(f"{target.name}.{os.getpid()}.part")
    try:
        generate_dataset(paths.dataset_job(folder, split, partial))
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return str(target)


def _data_id(path: Path):
    from phgen.io.dataset_reader import DatasetReader

    try:
        with DatasetReader(path) as reader:
            return reader.data_id
    except OSError:
        return None


def data(args) -> None:
    folders = [args.system] if args.system else [s.folder for s in paths.SYSTEMS.values()]
    splits = [args.split] if args.split else ["train", "test"]
    todo = []
    for folder in folders:
        for split in splits:
            path = paths.data_path(folder, split)
            if args.force or not path.is_file():
                todo.append((folder, split))
            elif _data_id(path) != paths.reference_data_id(folder, split):
                print(f"Warning: {path} is not the current reference dataset, so its results cannot "
                      "be submitted to the leaderboard. Use --force to replace it.")
            else:
                print(f"Already there: {path}")
    if not todo:
        return
    print(f"Generating {len(todo)} datasets in {paths.DATA_DIR}. This takes a few minutes.", flush=True)
    with ProcessPoolExecutor(max_workers=min(3, len(todo), os.cpu_count() or 1)) as pool:
        for path in pool.map(_generate, *zip(*todo)):
            print(f"Written: {path}", flush=True)


def serve(args) -> None:
    missing = [name for name, s in paths.SYSTEMS.items()
               if not all(paths.data_path(s.folder, split).is_file() for split in ("train", "test"))]
    if missing:
        print(f"No datasets for: {', '.join(missing)}. Create them with: phs-benchmark data")
    print(f"Files are stored in {paths.PHS_HOME}")
    print(f"Open http://localhost:{args.port} (Ctrl+C to stop)", flush=True)
    from benchmark_platform.app import serve as start

    start(args.port)


def examples(args) -> None:
    target = Path(args.folder)
    if target.exists() and any(target.iterdir()):
        sys.exit(f"{target} is not empty.")
    shutil.copytree(paths.EXAMPLES_DIR, target, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    print(f"Examples copied to {target.resolve()}")


def export(args) -> None:
    from benchmark_platform.leaderboard import export_run

    files = export_run(args.run, args.method, args.author, args.description, args.link)
    root = Path(args.output)
    folder = root / Path(next(iter(files))).parent
    if folder.exists() and not args.force:
        sys.exit(f"{folder} already exists. Use --force to replace it.")
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (root / name).write_bytes(content)
    print(f"Submission written to {folder}\nCheck it with: phs-benchmark verify \"{folder}\"\n"
          f"Then open a pull request: {paths.REPOSITORY_URL}/blob/HEAD/CONTRIBUTING.md")


def verify(args) -> None:
    from benchmark_platform.leaderboard import verify as check

    info = check(Path(args.folder))
    print(f"OK: the metrics of {info['method']} were reproduced.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="phs-benchmark", description="Port-Hamiltonian system "
                                     "identification benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("data", help="generate the datasets")
    p.add_argument("--system", choices=[s.folder for s in paths.SYSTEMS.values()])
    p.add_argument("--split", choices=["train", "test"])
    p.add_argument("--force", action="store_true", help="replace existing datasets")
    p.set_defaults(run_command=data)

    p = commands.add_parser("serve", help="start the app on this computer")
    p.add_argument("--port", type=int, default=6006)
    p.set_defaults(run_command=serve)

    p = commands.add_parser("examples", help="copy the example methods to a folder")
    p.add_argument("folder")
    p.set_defaults(run_command=examples)

    p = commands.add_parser("export", help="write the leaderboard submission of a run")
    p.add_argument("run", help="run ID, such as run_1: point at the method in the results table to see it")
    p.add_argument("--method", required=True)
    p.add_argument("--author", required=True)
    p.add_argument("--description", default="")
    p.add_argument("--link", default="", help="paper or code")
    p.add_argument("--output", default=".", help="root of your copy of the repository")
    p.add_argument("--force", action="store_true", help="replace an existing submission")
    p.set_defaults(run_command=export)

    p = commands.add_parser("verify", help="evaluate a submission again and compare its metrics; "
                            "this runs its code")
    p.add_argument("folder")
    p.set_defaults(run_command=verify)

    args = parser.parse_args(argv)
    from benchmark_platform.leaderboard import LeaderboardError

    try:
        args.run_command(args)
    except LeaderboardError as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
