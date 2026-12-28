from dataclasses import replace
from math import atan2

from hado import HadoManager, LatticeConfig, get_lattice_config



def cross_section(M, N, spacing):
    """Place 28 helices around a hollow, stepped four-point star, with alternating directions.

    Needs to take in 3 positional arguments as shown abvoe to match HadoManager signature
    """
    sites = [
        (x, y)
        for x in range(8)
        for y in range(8)
        if (x in (3, 4) or y in (3, 4) or (2 <= x <= 5 and 2 <= y <= 5))
        and not (x in (3, 4) and y in (3, 4))
    ]

    # Keep parity ordered around ring for crossover placement
    # 3.5 is diameter of DNA + 1.0 interhelix gap
    sites.sort(key=lambda point: atan2(point[1] - 3.5, point[0] - 3.5))
    return tuple(
        [((x - 3.5) * spacing, (y - 3.5) * spacing) for x, y in sites if (x + y) % 2 == parity]
        for parity in (0, 1)
    )


SQUARE_LATTICE = get_lattice_config("dna_square")

# Keep the same helix geometry and scaffold crossover opportunities as square, but allow
# each neighboring pair a staple crossover only every 64 bases (rather than 32).
SPARSE_CROSSOVERS: LatticeConfig = replace(
    SQUARE_LATTICE,
    name="dna_star_sparse",
    period=64,
    scaffold_xovers=tuple(
        tuple(
            tuple(offset + shift for shift in (0, 32) for offset in offsets)
            for offsets in group
        )
        for group in SQUARE_LATTICE.scaffold_xovers
    ),
    staple_xovers=((31, 32), (23, 24), (15, 16), (7, 8)),
)


def main():
    # Use identical geometry and cross-section in both exports for the figure.
    manager = HadoManager.load_default("plus_sign")
    manager.geometry.set_n_per_edge(28)
    manager.run(prepare_exports=False)
    manager.write_oxview(filename_no_extension=f"y_junction_star_default")

    manager = HadoManager.load_default("plus_sign")
    manager.geometry.set_n_per_edge(28)
    manager.set_lattice_config(SPARSE_CROSSOVERS)
    manager.set_cross_section_generator(cross_section)
    manager.run(prepare_exports=False)
    manager.write_oxview(filename_no_extension=f"y_junction_star_star")


if __name__ == "__main__":
    main()
