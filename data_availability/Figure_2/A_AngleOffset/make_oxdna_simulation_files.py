import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONDITIONS = ["default_mitered", "default_unmitered", "swapped_mitered", "swapped_unmitered"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "oxdna_files")
    parser.add_argument("--output", type=Path, default=HERE / "output_oxdna_files")
    parser.add_argument("--oxdna-executable", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--parallel", type=int, default=5)
    parser.add_argument("--designs", choices=["cube", "tetrapod", "y_junction"], nargs="+", default=["cube", "tetrapod", "y_junction"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.parallel < 1 or any(gpu < 0 for gpu in args.gpus) or len(set(args.gpus)) != len(args.gpus):
        parser.error("Parallel count must be positive; GPU IDs must be distinct and nonnegative")
    if not args.dry_run and args.oxdna_executable is None:
        parser.error("--oxdna-executable is required unless --dry-run is used")
    jobs = []
    for i, condition in enumerate(CONDITIONS):
        folder = args.inputs.resolve().joinpath(*condition.split("_"))
        for name in args.designs:
            for suffix in (".top", ".dat", "_membership.json"):
                if not (folder / f"{name}{suffix}").is_file():
                    parser.error(f"Missing input: {folder / (name + suffix)}")
        jobs.append((condition, folder, args.gpus[i % len(args.gpus)]))
    if args.dry_run:
        for condition, _, gpu in jobs:
            print(f"GPU {gpu}: {condition}; {', '.join(args.designs)}; 3 NEW replicates each")
        return
    from oxmps import create_mps_bash, SimulationInput, SimulationProtocol
    protocol = SimulationProtocol(name="min-relax-simulate")
    protocol.add_minimization(steps=1_000)
    protocol.add_relaxation(steps=2_000_000, dt=0.005)
    protocol.add_simulation(steps=100_000_000, print_conf_interval=100_000, dt=0.005)
    for condition, folder, gpu in jobs:
        inputs = [SimulationInput(path_dat=folder / f"{name}.dat", path_top=folder / f"{name}.top",
                                  protocol=protocol, num_seeds=3, filename=f"{name}_{condition}") for name in args.designs]
        create_mps_bash(simulation_inputs=inputs, oxdna_executable_path=str(args.oxdna_executable),
                        output_directory=args.output.resolve() / condition,
                        num_parallel_simulations=args.parallel, cuda_device=gpu,
                        use_retries=True, max_num_retries=3)


if __name__ == "__main__":
    main()
