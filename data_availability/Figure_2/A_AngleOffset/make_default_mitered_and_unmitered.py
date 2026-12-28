import argparse
from pathlib import Path

DESIGNS = {"y_junction": 30, "tetrapod": 18, "cube": 6}
HERE = Path(__file__).resolve().parent

def main():
    parser = argparse.ArgumentParser(description="Generate CURRENT-code default mitered/unmitered inputs; no simulation is run.")
    parser.add_argument("--output", type=Path, default=HERE / "oxdna_files")
    parser.add_argument("--designs", choices=DESIGNS, nargs="+", default=list(DESIGNS))
    args = parser.parse_args()
    from hado import HadoManager

    for name in args.designs:
        for state, skip in [("mitered", False), ("unmitered", True)]:
            manager = HadoManager.load_default(name)
            manager.geometry.set_n_per_edge(DESIGNS[name])
            manager.run(skip_mitering=skip)
            folder = args.output / "default" / state
            manager.write_oxview(filepath=folder)
            manager.write_oxdna(filepath=folder)
            manager.write_membership_json(filepath=folder)
            print(f"Wrote {folder / name}", flush=True)


if __name__ == "__main__":
    main()
