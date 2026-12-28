from dataclasses import replace
import argparse
from itertools import permutations
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from hado import HadoManager
from hado.core.automation.connections.connect_bundles import (
    _create_adjacency_graph,
    _decode_graph,
    _merge_cycles,
    decompose_design_into_bundles,
    get_rotated_positions,
)


def junction_links(bundles, matches, helix_bundles, offsets):
    """ Pick one incoming and one outgoing match per bundle (by closest distance) in a single cycle to connect scaffold """
    closest = {}
    for sender, receiver in matches:
        key = (helix_bundles[sender], helix_bundles[receiver])
        link = (np.linalg.norm(offsets[sender] - offsets[receiver]), sender, receiver)
        closest[key] = min(closest.get(key, link), link)

    first, *others = bundles
    cycles = []
    for order in permutations(others):
        pairs = list(zip((first, *order), (*order, first)))
        if all(pair in closest for pair in pairs):
            cycles.append([closest[pair] for pair in pairs])
    if not cycles:
        raise ValueError(f"No set of default matches can connect bundles {bundles} in one pass.")
    shortest = min(cycles, key=lambda cycle: sum(distance for distance, *_ in cycle))
    return [(sender, receiver) for _, sender, receiver in shortest]


def sparse_scaffold_path(design, connections):
    """ Most of this is duplicated from connect_bundles, but need to build a graph to solve the problem a bit
    differently here.
    """
    helix_bundles = design.get_helix_to_bundle()
    directions = design.get_scaffold_directions()
    edges = design.get_idx_edge_map()
    grid = design.get_helix_bundle_grid_locations()
    spacing = design.get_spacing_distance()
    centers = design.get_all_vertices()[edges].mean(axis=1)
    bundle_frames = decompose_design_into_bundles(design)
    rotated = get_rotated_positions(design, bundle_frames, connections.best_state)
    offsets = rotated - centers[helix_bundles]

    graph = nx.Graph()
    ends = {}
    for helix, bundle in enumerate(helix_bundles):
        for side, vertex in enumerate(edges[bundle]):
            node = 2 * helix + side
            ends[helix, vertex] = node
            graph.add_node(node, helix=helix, bundle=bundle, scaf_dir=directions[helix], internal=False)

    for vertex in range(len(design.geometry.vertices)):
        bundles = design.get_bundles_at_vertex(vertex)
        pairs = []
        if len(bundles) > 1:
            pairs = junction_links(bundles, connections.optimal_connections[vertex], helix_bundles, offsets)

        external_senders = {h for h, _ in pairs}
        external_receivers = {h for _, h in pairs}

        for bundle in bundles:
            senders = [h for h in design.get_sender_indices(bundle, vertex)[0] if h not in external_senders]
            receivers = [h for h in design.get_receiver_indices(bundle, vertex)[0] if h not in external_receivers]

            # Remaining 3' and 5' ends turn back to antiparallel lattice neighbors
            distances = cdist(grid[senders], grid[receivers])
            rows, columns = linear_sum_assignment(np.where(np.isclose(distances, spacing), 0, np.inf))
            pairs.extend((senders[i], receivers[j]) for i, j in zip(rows, columns))
        graph.add_edges_from((ends[h1, vertex], ends[h2, vertex]) for h1, h2 in pairs)

    # Add the 5'-to-3' segments last so the default decoder starts along helix 0
    graph.add_edges_from((2 * h, 2 * h + 1) for h in range(len(helix_bundles)))
    if any(degree != 2 for _, degree in graph.degree()):
        raise ValueError("Sparse scaffold routing requires a partner for every helix end.")
    adjacency = _create_adjacency_graph(graph, design)
    if not nx.is_connected(adjacency):
        raise ValueError("The scaffold cycles cannot be joined through internal lattice neighbors.")
    middle_pairs = []
    crossovers_per_bundle = dict.fromkeys(range(len(edges)), 0)
    for first, second in nx.minimum_spanning_edges(adjacency, data=False):
        h1, h2 = _merge_cycles(graph, first, second, design, adjacency, crossovers_per_bundle)
        crossovers_per_bundle[helix_bundles[h1]] += 1
        middle_pairs.append(tuple(sorted((h1, h2))))
    return _decode_graph(graph, middle_pairs)


class SparseScaffoldManager(HadoManager):
    # This manager object only replaces the vertex_matching, all the other steps (e.g., staple design) are
    # retained without having to modify / reimplement them giving designer greater control over individual
    # feature modification in an automated framework
    def vertex_matching_algorithm(self, design, **kwargs):
        matches = super().vertex_matching_algorithm(design, **kwargs)
        # Mitering and stapling consume the full matching. Swap only the scaffold path.
        return replace(matches, scaffold_helix_connections=sparse_scaffold_path(design, matches))


def main():
    designs = {"y_junction": 30, "tetrapod": 18, "cube": 6}
    parser = argparse.ArgumentParser(description="Generate CURRENT-code reduced-connectivity inputs; no simulation is run.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "oxdna_files")
    parser.add_argument("--designs", choices=designs, nargs="+", default=list(designs))
    args = parser.parse_args()
    for name in args.designs:
        for state, skip in [("mitered", False), ("unmitered", True)]:
            manager = SparseScaffoldManager.load_default(name)
            manager.geometry.set_n_per_edge(designs[name])
            manager.run(skip_mitering=skip)
            folder = args.output / "swapped" / state
            manager.write_oxview(filepath=folder)
            manager.write_oxdna(filepath=folder)
            manager.write_membership_json(filepath=folder)
            print(f"Wrote {folder / name}", flush=True)


if __name__ == "__main__":
    main()
