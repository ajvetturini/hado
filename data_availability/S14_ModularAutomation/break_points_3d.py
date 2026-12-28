import numpy as np

from hado import HadoManager
from hado.core.automation.autostaple.autobreak import simple_autobreak
from hado.core.automation.autostaple.breakpoint_labels import _select_scaffold_start_break_point
from hado.core.automation.pipeline.types import AutostapleResult


class OutwardBreakManager(HadoManager):
    def autostaple_algorithm(self, design, connections, mitered, **kwargs):
        # Use the default algorithm to get the valid breakpoints given the StapleArgs provided (StapleArgs
        # controls features like allowable # of nucleotides between crossovers, etc.)
        default = super().autostaple_algorithm(design, connections, mitered, **kwargs)
        candidates = default.metadata["constrained_breakpoints"]
        graph = candidates.copy()
        system = self.get_oxdna_system(design)

        # Project the backbone direction onto the radial vector of its helix.
        bundles = design.get_helix_to_bundle()
        radial = np.array([system.helix_frames[h]["midpoint_nm"] for h in range(len(bundles))])
        for bundle in np.unique(bundles):
            in_bundle = bundles == bundle
            radial[in_bundle] -= radial[in_bundle].mean(axis=0)
        outward = {
            (nt["helix"], nt["offset"])
            for nt in system.dat.values()
            if nt["strand_id"] != 1 and np.dot(radial[nt["helix"]], nt["a1"]) < 0
        }  # oxDNA's a1 points from the backbone toward the base.
        for site, data in graph.nodes(data=True):
            data["valid_breakpoint"] = data["valid_breakpoint"] and site in outward

        # Reuse the autobreak to select the candidates based on this
        breaks, _, cost = simple_autobreak(graph, design, design.staple_args)
        if not np.isfinite(cost):
            raise ValueError("The outward-facing candidates do not support a complete staple break plan.")

        design.set_staple_breaks(np.asarray(breaks, dtype=int).reshape(-1, 3))
        start = _select_scaffold_start_break_point(candidates.copy(), breaks, design.staple_args)
        design.set_scaffold_start_point(np.asarray(start))
        return AutostapleResult(design, cost, {"constrained_breakpoints": graph})


if __name__ == "__main__":
    manager = OutwardBreakManager.load_default("arrow")

    # Optional: run/export the matching design first, then load its simulated centroid
    # before rerunning staple breaking. Otherwise, idealized positional data is used.
    # manager.run()
    # manager.write_oxdna()
    # simulate ...
    # manager.load_oxdna_positions(centroid_dat="path/to/centroid.dat")

    manager.run()
    manager.write_oxview(filename_no_extension="arrow_outward_breaks")
