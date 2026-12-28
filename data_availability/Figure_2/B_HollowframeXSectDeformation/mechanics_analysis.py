import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from make_hado_mitered import DESIGNS, FAMILIES
from trajectory_analysis import NM, align_positions, centroid_rmsd, kabsch_sse, read_frames, unwrap_positions

HERE = Path(__file__).resolve().parent
RUN = ["family", "design", "helices_per_edge", "replicate"]
RUN_PATTERN = re.compile(r"(.+)_(\d+)HB_Replicate-(\d+)$")
COMPONENTS = ["bundle_pose_msd_nm2", "within_bundle_pose_msd_nm2", "cross_section_msd_nm2"]
METRICS = ["rmsd_nm", "angle_mae_deg", "core_total_msd_nm2", *COMPONENTS]
FRAME_COLUMNS = [*RUN, "timestep", "centroid_timestep", *METRICS]
CROSS_COLUMNS = [*RUN, "centroid_timestep", "edge", "section", "state", "helix_in_section", "x_nm", "y_nm", "major_width_nm", "minor_width_nm"]


@dataclass(frozen=True)
class SimulationRun:
    folder: Path
    name: str
    design: str
    helices: int
    replicate: int
    topology: Path
    initial: Path
    trajectory: Path

    @property
    def key(self):
        return f"{self.design}_{self.helices}HB"


def normalize_name(name):
    return name.casefold().replace(" ", "_")


def discover_runs(args):
    root = args.simulation_results
    if not root.is_dir():
        raise ValueError(f"Simulation results directory does not exist: {root}")
    folders = [root] if RUN_PATTERN.fullmatch(root.name) else sorted(
        path for path in root.rglob("*_Replicate-*") if path.is_dir() and RUN_PATTERN.fullmatch(path.name)
    )
    runs, seen = [], set()
    for folder in folders:
        match = RUN_PATTERN.fullmatch(folder.name)
        name = folder.name.rsplit("_Replicate-", 1)[0]
        design, helices, replicate = normalize_name(match[1]), int(match[2]), int(match[3])
        if args.designs and design not in args.designs:
            continue
        if args.helices and helices not in args.helices:
            continue
        if args.replicates and replicate not in args.replicates:
            continue
        if design not in FAMILIES:
            raise ValueError(f"Unknown design in replicate folder: {folder}")
        key = (design, helices, replicate)
        if key in seen:
            raise ValueError(f"Duplicate replicate {key}: {folder}")
        seen.add(key)
        # Accept both historical 'y junction' and current 'y_junction' filenames.
        topologies = [path for path in folder.glob("*.top") if normalize_name(path.stem) == normalize_name(name)]
        if len(topologies) != 1:
            raise ValueError(f"Expected one {name}.top (spaces/underscores accepted) in {folder}; found {len(topologies)}")
        topology = topologies[0]
        initial = topology.with_suffix(".dat")
        trajectory = folder / "3_simulation_trajectory.dat"
        for path in (initial, trajectory):
            if not path.is_file():
                raise ValueError(f"Missing simulation input: {path}")
        runs.append(SimulationRun(folder, topology.stem, design, helices, replicate, topology, initial, trajectory))
    if not runs:
        raise ValueError(f"No matching *_Replicate-* directories found in {root}")
    return runs


def mapping_roots(args):
    if args.design_inputs is not None:
        if not args.design_inputs.is_dir():
            raise ValueError(f"Design inputs directory does not exist: {args.design_inputs}")
        return [args.design_inputs]
    # A results root, one prepared GPU folder, or one replicate are all valid inputs.
    root = args.simulation_results
    roots = [HERE / "oxdna_files", root]
    for parent in (root, root.parent, root.parent.parent):
        roots.append(parent / "oxdna_files")
    return list(dict.fromkeys(path for path in roots if path.is_dir()))


def validate_mapping(run, metadata):
    """Check required fields in the mapping saved alongside the simulated inputs."""
    required = ["n_particles", "scaffold_nt", "strand_anchors", "edges", "vertices_nm", "membership"]
    if FAMILIES[run.design] == "hollowframe":
        required.append("pairs")
    if not all(key in metadata for key in required):
        raise ValueError(f"Incomplete analysis mapping for {run.key}")


def prepare_jobs(runs, args):
    candidates = {}
    for root in mapping_roots(args):
        for path in root.rglob("*_analysis.json"):
            key = normalize_name(path.name.removesuffix("_analysis.json"))
            candidates.setdefault(key, set()).add(path.resolve())
    jobs = []
    for run in runs:
        paths = sorted(candidates.get(normalize_name(run.key), []))
        for path in paths:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            try:
                validate_mapping(run, metadata)
            except ValueError:
                continue
            break
        else:
            raise ValueError(
                f"No complete particle mapping for {run.key}. Keep the *_analysis.json "
                "saved by make_hado_mitered.py with the simulated inputs, or point "
                "--design-inputs to that directory."
            )
        if FAMILIES[run.design] == "hollowframe":
            make_sections(metadata, args.slice_bp, args.trim_bp)
        jobs.append((run, path, args))
    return jobs


def unit(vectors):
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if np.any(lengths < 1e-12):
        raise ValueError("Cannot define an axis from coincident centers")
    return vectors / lengths


def make_sections(metadata, window, trim):
    """Nonoverlapping windows at common paired offsets of every helix on an edge."""
    pairs = np.asarray(metadata["pairs"], dtype=int)
    samples, arms = [], []
    for edge, vertices in enumerate(metadata["edges"]):
        local = pairs[pairs[:, 0] == edge]
        addresses = {
            int(helix): {int(row[2]): row[3:5] for row in local[local[:, 1] == helix]}
            for helix in np.unique(local[:, 1])
        }
        if not addresses:
            raise ValueError(f"No paired bases for edge {edge}")
        common = set.intersection(*(set(values) for values in addresses.values()))
        if not common:
            raise ValueError(f"No complete cross-section for edge {edge}")
        first = len(samples)
        for offset in range(min(common) + trim, max(common) - trim - window + 2, window):
            offsets = range(offset, offset + window)
            if set(offsets).issubset(common):
                samples.append([[values[position] for position in offsets] for values in addresses.values()])
        last = len(samples)
        if last - first < 3:
            raise ValueError(f"Edge {edge} has fewer than three complete sections; reduce --trim-bp or --slice-bp")
        arms.append((edge, *vertices, first, last))
    return np.asarray(samples, dtype=int), arms


def coarse_centers(positions, samples):
    """ Mean paired-nucleotide midpoints over each short axial window, in nm """
    return positions[samples].mean(axis=(-3, -2)) * NM


def angle_mae(frames, metadata):
    """
    Per-frame absolute angle error, averaged equally over all arm pairs.

    Axes use the first/last ~20% of mapped nucleotides on each helix, as in part A.
    Averaging these values over frames gives the replicate angle MAE.
    """
    vertices, edges = np.asarray(metadata["vertices_nm"]), metadata["edges"]
    errors = []
    for vertex, arms in metadata["membership"].items():
        vertex = int(vertex)
        axes, targets = {}, {}
        for arm, helices in arms.items():
            arm = int(arm)
            near, far = [], []
            for indices in helices.values():
                count = max(1, len(indices) // 5)
                near.extend(indices[:count])
                far.extend(indices[-count:])
            axes[arm] = unit(np.asarray([frame[far].mean(axis=0) - frame[near].mean(axis=0) for frame in frames]))
            other = next(v for v in edges[arm] if v != vertex)
            targets[arm] = unit(vertices[other] - vertices[vertex])
        for first, second in combinations(sorted(axes), 2):
            angles = np.degrees(np.arccos(np.clip(np.sum(axes[first] * axes[second], axis=-1), -1, 1)))
            ideal = np.degrees(np.arccos(np.clip(targets[first] @ targets[second], -1, 1)))
            errors.append(np.abs(angles - ideal))
    if not errors:
        raise ValueError("No inter-bundle angles in metadata")
    return np.mean(errors, axis=0)


def section_widths(sections, duplex_diameter):
    """
    Moment-based diameters of centers projected normal to the local axis.

    For a uniformly sampled elliptical ring, 2*sqrt(2*variance) gives its full
    principal diameters. Add an explicit duplex diameter as a width proxy.
    Eigenvalues avoid arbitrary PCA-axis directions for circular sections.
    """
    center = sections.mean(axis=-2)
    tangent = unit(np.gradient(center, axis=-2))
    radial = sections - center[..., None, :]
    radial -= np.sum(radial * tangent[..., None, :], axis=-1, keepdims=True) * tangent[..., None, :]
    covariance = np.swapaxes(radial, -1, -2) @ radial / sections.shape[-2]
    variances = np.maximum(np.linalg.eigvalsh(covariance), 0)
    major = 2 * np.sqrt(2 * variances[..., 2]) + duplex_diameter
    minor = 2 * np.sqrt(2 * variances[..., 1]) + duplex_diameter
    return major, minor


def cross_section_overlay(points, initial, arms, centroid_index, centroid_timestep, diameter):
    """
    Central section of edge 0: initial/centroid centers and native diameters.

    Called only for 18/30-HB hollowframes in replicate 1, as displayed in S17.
    Diameter projection retains the native local tangent used in the analysis.
    """
    edge, _, _, first, last = next(arm for arm in arms if arm[0] == 0)
    reference, centroid = initial[first:last], points[centroid_index, first:last]
    middle = len(reference) // 2
    origin = reference[middle] - reference[middle].mean(axis=0)
    tangent = unit(reference[middle + 1].mean(axis=0) - reference[middle - 1].mean(axis=0))
    radial = origin - (origin @ tangent)[:, None] * tangent
    _, _, basis = np.linalg.svd(radial, full_matrices=False)
    first_axis = basis[0]
    second_axis = unit(np.cross(tangent, first_axis))
    profiles = []
    widths = {state: section_widths(coordinates, diameter)
              for state, coordinates in (("initial", reference), ("centroid", centroid))}
    for state, coordinates in (("initial", reference[middle]), ("centroid", centroid[middle])):
        fitted = align_positions(reference[middle], coordinates) - reference[middle].mean(axis=0)
        for helix, (x, y) in enumerate(zip(fitted @ first_axis, fitted @ second_axis)):
            major, minor = widths[state]
            profiles.append({"centroid_timestep": centroid_timestep, "edge": edge, "section": middle, "state": state,
                             "helix_in_section": helix, "x_nm": x, "y_nm": y,
                             "major_width_nm": major[middle], "minor_width_nm": minor[middle]})
    return pd.DataFrame(profiles)


def displacement_components(points, timesteps, arms, centroid_index):
    """
    Nested rigid fits of paired-midpoint centers to the nucleotide centroid frame.

    Contributions add in squared-distance units on the same sampled core.
    They do not partition the all-nucleotide RMSD used in the main figure.
    """
    reference = points[centroid_index]
    count = points.shape[1] * points.shape[2]
    total = kabsch_sse(points.reshape(len(points), -1, 3), reference.reshape(-1, 3))
    per_arm = np.zeros(len(points))
    for _, _, _, first, last in arms:
        per_arm += kabsch_sse(points[:, first:last].reshape(len(points), -1, 3), reference[first:last].reshape(-1, 3))
    per_section = kabsch_sse(points, reference).sum(axis=1)
    if np.any(per_arm > total + 1e-7) or np.any(per_section > per_arm + 1e-7):
        raise ValueError("Nested rigid-fit residuals are inconsistent")
    return pd.DataFrame({
        "timestep": timesteps, "core_total_msd_nm2": total / count,
        "bundle_pose_msd_nm2": np.maximum(total - per_arm, 0) / count,
        "within_bundle_pose_msd_nm2": np.maximum(per_arm - per_section, 0) / count,
        "cross_section_msd_nm2": per_section / count,
    })


def analyze_run(job):
    run, metadata_path, args = job
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_mapping(run, metadata)
    hollowframe = FAMILIES[run.design] == "hollowframe"
    if hollowframe:
        samples, arms = make_sections(metadata, args.slice_bp, args.trim_bp)
    frames, timesteps, points = [], [], []
    eligible = 0
    for time, positions, box in read_frames(run.trajectory, metadata["n_particles"]):
        if time < args.start_step:
            continue
        eligible += 1
        if (eligible - 1) % args.frame_stride:
            continue
        unwrapped = unwrap_positions(positions, box, metadata)
        frames.append(unwrapped)
        timesteps.append(time)
        if hollowframe:
            points.append(coarse_centers(unwrapped, samples))
        if args.max_frames is not None and len(frames) >= args.max_frames:
            break
    if len(frames) < 2:
        raise ValueError(f"Fewer than two retained frames in {run.trajectory}")
    timesteps = np.asarray(timesteps)
    rmsd, centroid_index, _ = centroid_rmsd(frames)
    mae = angle_mae(frames, metadata)
    del frames
    centroid_time = timesteps[centroid_index]
    frame_table = pd.DataFrame({
        "timestep": timesteps, "centroid_timestep": centroid_time,
        "rmsd_nm": rmsd, "angle_mae_deg": mae,
    })
    outputs = {"trajectory_metrics": frame_table}
    if hollowframe:
        points = np.asarray(points)
        components = displacement_components(points, timesteps, arms, centroid_index)
        outputs["trajectory_metrics"] = frame_table.merge(components, on="timestep", validate="one_to_one")
        if run.helices in (18, 30) and run.replicate == 1:
            initial_frames = list(read_frames(run.initial, metadata["n_particles"]))
            if len(initial_frames) != 1:
                raise ValueError("Initial .dat must contain exactly one configuration")
            _, positions, box = initial_frames[0]
            initial = coarse_centers(unwrap_positions(positions, box, metadata), samples)
            outputs["cross_sections"] = cross_section_overlay(
                points, initial, arms, centroid_index, centroid_time, args.duplex_diameter_nm,
            )
    for table in outputs.values():
        for key, value in reversed(list(zip(RUN, (FAMILIES[run.design], run.design, run.helices, run.replicate)))):
            table.insert(0, key, value)
    return outputs


def summarize(trajectory_metrics):
    """One time mean per replicate; fraction = time-mean part / time-mean total."""
    replicates = trajectory_metrics.groupby(RUN)[METRICS].mean()
    replicates["n_frames"] = trajectory_metrics.groupby(RUN).size()
    for metric in COMPONENTS:
        replicates[metric.replace("_msd_nm2", "_fraction")] = replicates[metric] / replicates.core_total_msd_nm2.replace(0, np.nan)
    metrics = [column for column in replicates if column != "n_frames"]
    summary = replicates.groupby(RUN[:-1])[metrics].agg(["mean", "min", "max"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary["n_replicates"] = replicates.groupby(RUN[:-1]).size()
    return replicates.reset_index(), summary.reset_index()


def write_results(tables, output, parameters):
    """One upload archive: two tidy CSVs and the settings needed to interpret them."""
    frames = tables["trajectory_metrics"].reindex(columns=FRAME_COLUMNS).sort_values([*RUN, "timestep"])
    profiles = tables.get("cross_sections", pd.DataFrame(columns=CROSS_COLUMNS)).reindex(columns=CROSS_COLUMNS)
    profiles = profiles.sort_values([*RUN, "edge", "section", "state", "helix_in_section"])
    if frames.duplicated([*RUN, "timestep"]).any() or not np.isfinite(frames[["rmsd_nm", "angle_mae_deg"]]).all().all():
        raise ValueError("Duplicate frames or nonfinite RMSD/angle MAE")
    core = frames[frames.family.eq("hollowframe")]
    if not np.isfinite(core[["core_total_msd_nm2", *COMPONENTS]]).all().all():
        raise ValueError("Nonfinite hollowframe MSD measurements")
    if not np.allclose(core[COMPONENTS].sum(axis=1), core.core_total_msd_nm2, rtol=1e-9, atol=1e-9):
        raise ValueError("MSD contributions do not add to core total")
    replicates, configurations = summarize(frames)
    parameters = {**parameters, "n_replicates": len(replicates), "n_configurations": len(configurations),
                  "csv_files": ["trajectory_metrics.csv", "cross_sections.csv"],
                  "summary_convention": "Average frames within each replicate, then weight replicates equally. Component fractions are ratios of replicate time means; whiskers span replicate minima/maxima.",
                  "cross_section_diameters": "State-specific major/minor diameter proxies repeat for each helix center in the same section; they are measurements of the displayed initial/centroid section, not trajectory means."}
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "trajectory_analysis.zip"
    temporary = output / ".trajectory_analysis.zip.tmp"
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("trajectory_metrics.csv", frames.to_csv(index=False))
            archive.writestr("cross_sections.csv", profiles.to_csv(index=False))
            archive.writestr("analysis_parameters.json", json.dumps(parameters, indent=2) + "\n")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulation-results", type=Path, required=True, help="Results root, prepared GPU folder, or one *_Replicate-* folder (searched recursively)")
    parser.add_argument("--design-inputs", type=Path, help="Optional directory of *_analysis.json mappings saved with the simulated inputs; otherwise discover them automatically")
    parser.add_argument("--output", type=Path, default=HERE / "reanalyzed_data", help="Directory for NEW trajectory_analysis.zip; original_data is preserved by default")
    parser.add_argument("--workers", type=int, default=2, help="Each worker holds one replicate's positions in memory (default: 2)")
    parser.add_argument("--designs", nargs="+", type=normalize_name, choices=DESIGNS, help="Optional design subset")
    parser.add_argument("--helices", nargs="+", type=int, help="Optional helix-count subset")
    parser.add_argument("--replicates", nargs="+", type=int, help="Optional replicate-number subset")
    parser.add_argument("--check-inputs", action="store_true", help="Discover runs and verify saved mappings without reading production trajectories")
    parser.add_argument("--slice-bp", type=int, default=7)
    parser.add_argument("--trim-bp", type=int, default=7)
    parser.add_argument("--start-step", type=int, default=0, help="Discard earlier production frames before all measurements, including centroid selection")
    parser.add_argument("--frame-stride", type=int, default=1, help="Retain every Nth frame after --start-step (default: all frames)")
    parser.add_argument("--max-frames", type=int, help="Analyze at most N retained frames per replicate, for a quick exploratory check")
    parser.add_argument("--duplex-diameter-nm", type=float, default=2.0, help="Explicit envelope-width assumption")
    args = parser.parse_args()
    if args.workers < 1 or args.slice_bp < 1 or args.trim_bp < 0 or args.start_step < 0 or not np.isfinite(args.duplex_diameter_nm) or args.duplex_diameter_nm <= 0:
        parser.error("Workers, slice width and duplex diameter must be positive; trimming and start step nonnegative")
    if args.frame_stride < 1 or (args.max_frames is not None and args.max_frames < 2):
        parser.error("Frame stride must be positive and --max-frames must be at least 2")
    if any(value < 1 for value in (args.helices or []) + (args.replicates or [])):
        parser.error("Helix counts and replicate numbers must be positive")
    try:
        runs = discover_runs(args)
        print(f"Found {len(runs)} replicates across {len({run.key for run in runs})} designs.", flush=True)
        jobs = prepare_jobs(runs, args)
    except (ValueError, OSError, ImportError) as error:
        parser.error(str(error))
    print(f"Found inputs and checked required mapping fields for all {len(runs)} replicates.", flush=True)
    if args.check_inputs:
        return
    results = {}
    def collect(run, tables):
        for name, table in tables.items():
            results.setdefault(name, []).append(table)
        print(f"Analyzed {run.folder.name} ({len(tables['trajectory_metrics'])} frames)", flush=True)

    if args.workers == 1:
        for job in jobs:
            collect(job[0], analyze_run(job))
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
            futures = {pool.submit(analyze_run, job): job[0] for job in jobs}
            for future in as_completed(futures):
                run = futures[future]
                try:
                    collect(run, future.result())
                except Exception as error:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(f"Analysis failed for {run.folder}: {error}") from error
    tables = {name: pd.concat(parts, ignore_index=True) for name, parts in results.items()}
    parameters = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    parameters["runs"] = [str(run.folder) for run in runs]
    parameters["mappings"] = {job[0].key: str(job[1]) for job in jobs}
    parameters["s17_overlay_selection"] = {"helices_per_edge": [18, 30], "replicate": 1, "edge": 0, "section": "central"}
    print(f"Wrote {write_results(tables, args.output, parameters)}")


if __name__ == "__main__":
    main()
