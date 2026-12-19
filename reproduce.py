"""Rebuild displays from archived outputs or repeat the numerical study in a new directory."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("render", "full", "checks"))
    parser.add_argument("directory", type=Path, help="New output directory")
    args = parser.parse_args()
    dest = args.directory.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUTF8="1")
    env.setdefault("NUMBA_NUM_THREADS", str(min(12, os.cpu_count() or 1)))
    def run(name):
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, "-u", str(ROOT / "src" / (name + ".py"))],
                       env=env, cwd=dest, check=True)
    if args.mode == "render":
        shutil.copytree(ROOT / "reference", dest / "results")
    else:
        for name in ("theory", "bound", "scores", "reflection"):
            run(name)
        if args.mode == "full":
            run("simulation")
    if args.mode != "checks":
        run("display")
        for pattern, count in (("figures_en/*.pdf", 5), ("tables/*_en.tex", 10), ("tables/numbers*.tex", 1)):
            found = list((dest / "output").glob(pattern))
            if len(found) != count or not all(f.stat().st_size for f in found):
                raise RuntimeError(f"Unexpected outputs for {pattern}")
    hashes = {f.relative_to(dest).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in sorted(dest.rglob("*")) if f.is_file()}
    (dest / "checksums.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("Completed", dest)

if __name__ == "__main__":
    main()
