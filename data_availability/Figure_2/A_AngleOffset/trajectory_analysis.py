import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from ctypes import c_long, sizeof
from functools import partial
from io import BytesIO
from itertools import combinations, product
from mmap import ACCESS_READ, mmap
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


here = Path(__file__).resolve().parent
membership_path = here / "oxdna_files"
output_path = here / "reanalyzed_csvs" / "trajectory_analysis.csv"
ideal_angles = {"cube": 90.0, "tetrapod": np.degrees(np.arccos(-1 / 3)), "y_junction": 120.0}
max_offset = (1 << (8 * sizeof(c_long) - 1)) - 1


def read_frames(top, trajectory):
    from oxDNA_analysis_tools.UTILS.data_structures import Configuration, ConfInfo, TrajInfo
    from oxDNA_analysis_tools.UTILS.RyeReader import get_confs
    with trajectory.open("rb") as stream, mmap(stream.fileno(), 0, access=ACCESS_READ) as data:
        for _ in range(3):
            stream.readline()
        fields = len(stream.readline().split())
        if data[:4] != b"t = " or fields not in (9, 15):
            raise ValueError(f"Invalid oxDNA trajectory: {trajectory}")

        # Index one block at a time with Python integers to preserve large file offsets.
        start = 0
        while start < len(data):
            chunk = []
            for index in range(20):
                boundary = data.find(b"\nt = ", start)
                end = len(data) if boundary == -1 else boundary + 1
                chunk.append(ConfInfo(start, end - start, index))
                start = end
                if start == len(data):
                    break
            if start <= max_offset and fields == 15:
                traj = TrajInfo(str(trajectory), len(chunk), chunk, fields == 15)
                confs = get_confs(top, traj, 0, len(chunk))

                yield from confs
                continue

            # Legacy readers require 15 fields; Windows readers also have 32-bit offsets.
            for frame in chunk:
                block = data[frame.offset : frame.offset + frame.size]
                time, box, energy, particles = block.split(b"\n", 3)
                positions = np.loadtxt(BytesIO(particles), usecols=(0, 1, 2), ndmin=2)
                yield Configuration(
                    int(time.split()[-1]), np.fromstring(box[3:], sep=" "),
                    np.fromstring(energy[3:], sep=" "), positions, None, None,
                )


def rmsd(positions, reference):
    """ Kabsch RMSD converted to nm from oxDNA units (0.8518) """
    from oxDNA_analysis_tools.pca import align_positions
    delta = align_positions(reference, positions) - reference
    return 0.8518 * np.sqrt(np.einsum("ij,ij->", delta, delta) / len(delta))


def build_endpoints(membership, percentage):
    """Use floor(length * percentage / 100), with at least one nucleotide per end."""
    endpoints = {}
    pairs = []
    for vertex, arms in sorted(membership.items(), key=lambda item: int(item[0])):
        vertex = int(vertex)
        for arm, helices in arms.items():
            near, far = [], []
            for indices in helices.values():
                count = max(1, int(len(indices) * percentage / 100))
                near.extend(indices[:count])
                far.extend(indices[-count:])
            endpoints[vertex, int(arm)] = near, far
        pairs.extend((vertex, a, b) for a, b in combinations(sorted(map(int, arms)), 2))

    return endpoints, pairs


def analyze_trajectory(trajectory, endpoint_percentages=(20.0,), membership_root=None):
    from oxDNA_analysis_tools.pca import align_positions
    from oxDNA_analysis_tools.UTILS.RyeReader import get_top_info, inbox
    run = trajectory.parent
    condition = run.parent.name
    design, replicate = run.name.split(f"_{condition}_Replicate-")
    membership_file = (membership_root or membership_path).joinpath(*condition.split("_"), f"{design}_membership.json")
    membership = json.loads(membership_file.read_text(encoding="utf-8"))
    top = get_top_info(str(run / f"{design}.top"))

    selections = {
        percentage: build_endpoints(membership, percentage)
        for percentage in endpoint_percentages
    }

    # Keep one replicate's aligned positions in memory to avoid rereading its trajectory.
    frames, timesteps = [], []
    for conf in read_frames(top, trajectory):
        positions = inbox(conf).positions
        if positions.shape != (top.nbases, 3) or not np.isfinite(positions).all():
            raise ValueError(f"Invalid positions at timestep {conf.time} in {trajectory}")

        positions -= positions.mean(axis=0)
        if not frames:
            reference = positions
        frames.append(align_positions(reference, positions))
        timesteps.append(conf.time)

    mean = sum(frames) / len(frames)
    centroid_index = min(range(len(frames)), key=lambda i: rmsd(frames[i], mean))
    centroid = frames[centroid_index]
    centroid_timestep = timesteps[centroid_index]
    ideal = ideal_angles[design]
    rows = []
    for timestep, positions in zip(timesteps, frames):
        deviation = rmsd(positions, centroid)
        for percentage, (endpoints, pairs) in selections.items():
            axes = {}
            for arm, (near, far) in endpoints.items():
                axis = positions[far].mean(axis=0) - positions[near].mean(axis=0)
                axes[arm] = axis / np.linalg.norm(axis)
            for vertex, arm_a, arm_b in pairs:
                cosine = axes[vertex, arm_a] @ axes[vertex, arm_b]
                angle = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
                rows.append((
                    condition, design, int(replicate), timestep, centroid_timestep, deviation,
                    vertex, arm_a, arm_b, angle, angle - ideal, percentage,
                ))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-results", type=Path, required=True)
    parser.add_argument("--membership-root", type=Path, default=membership_path)
    parser.add_argument(
        "--output", type=Path,
        help="Output CSV (default: trajectory_analysis.csv, or trajectory_analysis_sensitivity.csv for a sweep)",
    )
    parser.add_argument(
        "--endpoint-percentages", type=float, nargs="+", default=[20.0], metavar="PERCENT",
        help="Percentage from EACH end of each helix used for the arm axis (default: 20; e.g. 10 20 30 40)",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    if any(not 0 < value <= 50 for value in args.endpoint_percentages):
        parser.error("--endpoint-percentages must contain finite values greater than 0 and at most 50")
    if len(set(args.endpoint_percentages)) != len(args.endpoint_percentages):
        parser.error("--endpoint-percentages must not contain duplicates")
    if args.output is None:
        args.output = (
            output_path.with_name(f"{output_path.stem}_sensitivity.csv")
            if len(args.endpoint_percentages) > 1 else output_path
        )

    trajectories = []
    for layout, mitering, design, replicate in product(
        ("default", "swapped"), ("mitered", "unmitered"), ideal_angles, range(1, 4)
    ):
        condition = f"{layout}_{mitering}"
        run = args.simulation_results / condition / f"{design}_{condition}_Replicate-{replicate}"
        trajectory = run / "3_simulation_trajectory.dat"
        if not trajectory.is_file():
            raise SystemExit(f"Missing production trajectory: {trajectory}")
        trajectories.append(trajectory)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=args.output.parent, delete=False
    ) as stream:
        temporary_csv = Path(stream.name)
        try:
            writer = csv.writer(stream)
            writer.writerow((
                "condition", "design", "replicate", "timestep", "centroid_timestep", "RMSD (nm)",
                "junction", "arm_a", "arm_b", "angle (deg)", "angle_offset (deg)", "endpoint_percent",
            ))
            analyze = partial(analyze_trajectory, endpoint_percentages=args.endpoint_percentages,
                              membership_root=args.membership_root)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for trajectory, rows in zip(trajectories, pool.map(analyze, trajectories)):
                    writer.writerows(rows)
                    print(f"Analyzed {trajectory.parent.name} at endpoint percentages {args.endpoint_percentages}", flush=True)
            stream.close()
            temporary_csv.replace(args.output)
        finally:
            stream.close()
            temporary_csv.unlink(missing_ok=True)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
