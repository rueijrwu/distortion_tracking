"""Replay an earlier finite-eye study with its original command-line arguments."""

from pathlib import Path
import runpy
import sys


def main():
    here = Path(__file__).resolve().parent
    studies = {path.stem: path for path in here.glob("*.py") if not path.name.startswith("_")}
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help", "--list"):
        print("Usage: python Script/finite_studies STUDY [original arguments]")
        print("\n".join(sorted(studies)))
        return
    name = sys.argv[1].removesuffix(".py")
    if name not in studies:
        raise SystemExit(f"Unknown finite study {name!r}. Use --list to see the available names.")
    # Historical studies use flat imports from each other and the shared optical helpers.
    sys.path[:0] = [str(here), str(here.parent)]
    sys.argv = [str(studies[name]), *sys.argv[2:]]
    runpy.run_path(str(studies[name]), run_name="__main__")


if __name__ == "__main__":
    main()
