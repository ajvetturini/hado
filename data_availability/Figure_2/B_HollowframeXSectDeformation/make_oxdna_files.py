import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "oxdna_files")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--oxdna-executable", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true", help="List assignments without importing oxMPS or writing simulation files")
    args = parser.parse_args()
    if args.parallel < 1 or any(gpu < 0 for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("Parallel count must be positive and GPU IDs distinct and nonnegative")
    if not args.dry_run and args.oxdna_executable is None:
        parser.error("--oxdna-executable is required unless --dry-run is used")
    paths = sorted(args.inputs.resolve().glob("*/*.top"))
    if not paths:
        parser.error(f"No design inputs found in {args.inputs}")
    assignments = {gpu: [] for gpu in args.gpus}
    for index, path in enumerate(paths):
        for required in (path.with_suffix(".dat"), path.with_name(f"{path.stem}_analysis.json")):
            if not required.is_file():
                parser.error(f"Missing design input: {required}")
        assignments[args.gpus[index % len(args.gpus)]].append(path.with_suffix(""))
    if args.dry_run:
        for gpu, designs in assignments.items():
            for design in designs:
                print(f"GPU {gpu}: {design.name}, 3 replicates")
        return

    from oxmps import SimulationInput, SimulationProtocol, create_mps_bash

    protocol = SimulationProtocol(name="min-relax-simulate")
    protocol.add_minimization(steps=1_000)
    protocol.add_relaxation(steps=2_000_000, dt=0.005, max_density_multiplier=5.0)
    protocol.add_simulation(steps=100_000_000, print_conf_interval=100_000, dt=0.005, max_density_multiplier=5.0)
    for gpu, designs in assignments.items():
        if not designs:
            continue
        create_mps_bash(
            simulation_inputs=[SimulationInput(path_dat=p.with_suffix(".dat"), path_top=p.with_suffix(".top"), protocol=protocol, num_seeds=3) for p in designs],
            oxdna_executable_path=str(args.oxdna_executable),
            output_directory=args.output.resolve() / f"oxdna_files_prepared_{gpu}",
            num_parallel_simulations=args.parallel, cuda_device=gpu,
            use_retries=True, max_num_retries=3,
        )


if __name__ == "__main__":
    main()
