from io import BytesIO

import numpy as np

NM = 0.8518


def read_frames(path, n_particles):
    """ Stream standard oxDNA text (9 or 15 columns) without a compiled reader. """
    with path.open("rb") as source:
        previous = None
        while header := source.readline():
            try:
                if not header.startswith(b"t = "):
                    raise ValueError("Expected a 't = ' frame header")
                timestep = int(header.split(b"=", 1)[1])
                box_line, energy = source.readline(), source.readline()
                if not box_line.startswith(b"b = ") or not energy.startswith(b"E = "):
                    raise ValueError("Missing box/energy header")
                box = np.fromstring(box_line.split(b"=", 1)[1], sep=" ")
                if box.shape != (3,) or not np.isfinite(box).all() or np.any(box <= 0):
                    raise ValueError("Invalid periodic box")
                lines = [source.readline() for _ in range(n_particles)]
                if any(len(line.split()) not in (9, 15) for line in lines):
                    raise ValueError("Incomplete frame or invalid particle columns")
                positions = np.loadtxt(BytesIO(b"".join(lines)), usecols=(0, 1, 2), ndmin=2)
                if positions.shape != (n_particles, 3) or not np.isfinite(positions).all():
                    raise ValueError("Invalid particle positions")
                if previous is not None and timestep <= previous:
                    raise ValueError("Timesteps must increase strictly; check concatenated restarts")
            except ValueError as error:
                raise ValueError(f"{path}, frame after timestep {previous}: {error}") from error
            previous = timestep
            yield timestep, positions, box


def unwrap_positions(positions, box, metadata):
    """ Unwrap strand bonds, then attach each staple to a paired scaffold base """
    anchors = np.asarray(metadata["strand_anchors"], dtype=int)
    if anchors[0, 0] != 0 or anchors[0, 1] != metadata["scaffold_nt"] or anchors[-1, 1] != len(positions):
        raise ValueError("Strand assignments differ from the configuration")
    steps = np.diff(positions, axis=0)
    steps -= box * np.rint(steps / box)
    steps[anchors[1:, 0] - 1] = 0
    unwrapped = np.vstack([np.zeros(3), np.cumsum(steps, axis=0)])
    for start, end, scaffold, staple in anchors[1:]:
        separation = positions[staple] - positions[scaffold]
        separation -= box * np.rint(separation / box)
        unwrapped[start:end] += unwrapped[scaffold] + separation - unwrapped[staple]
    return unwrapped - unwrapped.mean(axis=0)


def align_positions(reference, positions):
    """ Kabsch fit of row-vector positions, excluding reflections """
    first = positions - positions.mean(axis=0)
    target = reference - reference.mean(axis=0)
    left, _, right = np.linalg.svd(first.T @ target)
    correction = np.eye(3)
    correction[-1, -1] = np.linalg.det(left @ right)
    return first @ left @ correction @ right + reference.mean(axis=0)


def centroid_rmsd(frames):
    """
    Nearest sampled frame to the first-frame-aligned mean.

    Returns RMSDs in nm, the centroid index, and aligned centroid positions.
    Each RMSD includes an independent proper rigid fit to that centroid.
    Replaces list entries with aligned frames to avoid holding a second trajectory.
    """
    if len(frames) < 2:
        raise ValueError("At least two retained frames are required")
    reference = frames[0]
    for index, frame in enumerate(frames):
        frames[index] = align_positions(reference, frame)
    mean = sum(frames) / len(frames)
    distances = [np.mean(np.sum((align_positions(mean, frame) - mean) ** 2, axis=1)) for frame in frames]
    index = int(np.argmin(distances))
    centroid = frames[index]
    values = [NM * np.sqrt(np.mean(np.sum((align_positions(centroid, frame) - centroid) ** 2, axis=1))) for frame in frames]
    return np.asarray(values), index, centroid


def kabsch_sse(first, second):
    """ Batched squared residual in input units after independent rigid fits """
    first = first - first.mean(axis=-2, keepdims=True)
    second = second - second.mean(axis=-2, keepdims=True)
    left, singular, right = np.linalg.svd(np.swapaxes(first, -1, -2) @ second)
    sign = np.where(np.linalg.det(left @ right) < 0, -1.0, 1.0)
    trace = singular[..., 0] + singular[..., 1] + sign * singular[..., 2]
    return np.maximum(np.sum(first * first + second * second, axis=(-2, -1)) - 2 * trace, 0)
