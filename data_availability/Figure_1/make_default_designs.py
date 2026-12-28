import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

HERE = Path(__file__).resolve().parent


def geometry_stats(manager):
    lengths = np.asarray(manager.geometry.edge_lengths_nm)
    return {"# vertices": len(manager.geometry.vertices), "# edges": len(manager.geometry.edges),
            "N per edge": int(manager.geometry.n_per_edge[0]),
            "edge_length_min_nm": float(lengths.min()), "edge_length_mean_nm": float(lengths.mean()),
            "edge_length_max_nm": float(lengths.max()), "lattice_type": manager.scaffold_args.lattice_type}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE.parents[1] / "hado/app/pages/default_inputs")
    parser.add_argument("--output", type=Path, default=HERE / "timed_results_regenerated.json")
    parser.add_argument("--designs", nargs="+", help="Optional default input stems, e.g. cube arrow")
    parser.add_argument("--helices", type=int, nargs="+", help="Optional subset of the benchmark helix counts")
    args = parser.parse_args()
    from hado import HadoManager
    paths = sorted(args.inputs.glob("*.hado"))
    if args.designs:
        missing = set(args.designs) - {p.stem for p in paths}
        if missing:
            parser.error(f"Unknown input designs: {sorted(missing)}")
        paths = [p for p in paths if p.stem in args.designs]
    if not paths:
        parser.error(f"No .hado inputs found in {args.inputs}")
    results = {}
    for path in paths:
        initial = HadoManager.load(path)
        degrees = Counter(v for edge in initial.geometry.edges for v in edge)
        counts = [12, 18, 30] if 1 in degrees.values() else [2, 3, 4, 6]
        for n in counts:
            if args.helices and n not in args.helices:
                continue
            manager = HadoManager.load(path)
            stats = {"input_file": path.name, "N per edge": n, "runtime": None,
                     "num_nts": None, "num_staples": None, "error": [False, None]}
            try:
                manager.geometry.set_n_per_edge(n)
                stats.update(geometry_stats(manager))
                start = time.perf_counter()
                try:
                    manager.run()
                finally:
                    stats["runtime"] = time.perf_counter() - start
                model = manager.get_nucleotide_model()
                stats["num_nts"] = int(np.sum(model.get_scaffold_nucleotides()))
                stats["num_staples"] = len(model.get_ordered_staple_nts())
            except Exception as error:
                stats["error"] = [True, str(error)]
            results[f"{path.stem}_{n}"] = stats
            print(f"{path.stem}_{n}: {stats['runtime']} s; error={stats['error']}", flush=True)
    if not results:
        parser.error("No configurations selected by the requested helix counts")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote NEW benchmark results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
