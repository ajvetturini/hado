import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DESIGNS = {
    "cube": (2, 4, 6), "tetrahedron": (2, 4, 6), "octahedron": (2, 4, 6),
    "y_junction": (2, 6, 12, 18, 30), "arrow": (2, 6, 12, 18, 30),
    "tetrapod": (2, 6, 12, 18, 30),
}
FAMILIES = {name: "wireframe" if name in ("cube", "tetrahedron", "octahedron") else "hollowframe" for name in DESIGNS}


def analysis_metadata(manager, name):
    """ Use the exporter's particle IDs, not a regenerated/assumed strand order """
    model = manager.get_nucleotide_model()
    system = model.get_oxdna_system()
    scaffold_nt = len(system.strand_paths[0])
    anchors = [[0, scaffold_nt, 0, 0]]
    for strand in system.strands[1:]:
        monomers = strand["monomers"]
        anchor = next((m for m in monomers if 0 <= m.get("bp", -1) < scaffold_nt), None)
        if anchor is None:
            raise ValueError("Every staple must have a scaffold pair for periodic unwrapping")
        anchors.append([monomers[0]["id"], monomers[-1]["id"] + 1, anchor["bp"], anchor["id"]])
    helix_to_bundle = model.get_helix_to_bundle()
    pairs = [
        [int(helix_to_bundle[m["helix"]]), m["helix"], m["offset"], m["id"], m["bp"]]
        for m in system.dat.values() if m["id"] < scaffold_nt and "bp" in m
    ]
    return {
        "name": name, "n_particles": len(system.dat), "scaffold_nt": scaffold_nt,
        "strand_anchors": anchors, "pairs": pairs,
        "edges": model.get_idx_edge_map().tolist(),
        "vertices_nm": np.asarray(model.geometry.vertices).tolist(),
        "membership": manager.get_membership_json(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "oxdna_files")
    parser.add_argument("--designs", nargs="+", choices=DESIGNS, default=list(DESIGNS))
    parser.add_argument("--helices", nargs="+", type=int, help="Optional subset of each design's helix counts")
    args = parser.parse_args()
    if args.helices and any(not any(h in DESIGNS[d] for d in args.designs) for h in args.helices):
        parser.error("Each requested helix count must belong to at least one selected design")
    from hado import HadoManager

    for design in args.designs:
        for helices in DESIGNS[design]:
            if args.helices and helices not in args.helices:
                continue
            # A fresh manager preserves the same geometry for every helix count.
            manager = HadoManager.load_default(design)
            manager.geometry.set_n_per_edge(helices)
            manager.run()
            name, folder = f"{design}_{helices}HB", args.output / design
            manager.write_oxdna(filepath=folder, filename_no_extension=name)
            metadata = analysis_metadata(manager, name)
            (folder / f"{name}_analysis.json").write_text(json.dumps(metadata) + "\n")
            print(f"Wrote {folder / name} (.top, .dat, _analysis.json)", flush=True)


if __name__ == "__main__":
    main()
