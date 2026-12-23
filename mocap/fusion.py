"""Fusion motion capture: one take out of several models' reconstructions.

ExMR is the primary. FlowHMR and GVHMR reconstructions of the same clip are
turned into the primary's world (a heading and a floor position), then combined:

* joints and body heading: weighted rotation mean that lets an estimate which
  disagrees with the others fade out instead of being averaged in;
* travel: the median of the models' frame-to-frame velocities, so one model's
  jump or drift does not move the character;
* fingers: the same rotation mean over the models that solved hands.

Every input is a dict of numpy arrays in SMPL layout (axis-angle).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

# How much each model is trusted before the frame-by-frame agreement test.
WEIGHTS = {'exmr': 1.0, 'flowhmr': 1.0, 'gvhmr': 0.7}
AGREEMENT_SIGMA = np.radians(25.0)
ROTATION_KEYS = ('global_orient', 'body_pose', 'left_hand_pose', 'right_hand_pose')


def _matrices(vectors):
    vectors = np.asarray(vectors, dtype=np.float64)
    frames = len(vectors)
    flat = vectors.reshape(-1, 3)
    return Rotation.from_rotvec(flat).as_matrix().reshape(frames, -1, 3, 3)


def _vectors(matrices):
    frames = len(matrices)
    flat = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec()
    return flat.reshape(frames, -1)


def _project(matrices):
    """Nearest rotation to each matrix (chordal mean after summing)."""
    u, _, vt = np.linalg.svd(matrices)
    sign = np.sign(np.linalg.det(u @ vt))
    u[..., :, -1] *= sign[..., None]
    return u @ vt


def _angle(a, b):
    trace = np.einsum('...ij,...ij->...', a, b)
    return np.arccos(np.clip((trace - 1) / 2, -1, 1))


def blend_rotations(estimates, weights):
    """Fuse (models, T, J, 3, 3) rotations with per-model base weights."""
    stack = np.asarray(estimates)
    count = len(stack)
    base = np.asarray(weights, dtype=np.float64)[:, None, None]
    if count == 1:
        return stack[0]
    # The medoid is the estimate the others are closest to, frame by frame.
    spread = np.stack([
        sum(base[j] * _angle(stack[i], stack[j]) for j in range(count)) for i in range(count)])
    medoid = np.take_along_axis(stack, spread.argmin(0)[None, ..., None, None], 0)[0]
    trust = np.stack([base[i] * np.exp(-(_angle(stack[i], medoid) / AGREEMENT_SIGMA) ** 2)
                      for i in range(count)])
    trust = np.broadcast_to(trust, stack.shape[:3]).copy()
    # Smoothed in time so a model never switches in or out within one frame.
    trust = gaussian_filter1d(trust, 2.0, axis=1, mode='nearest') + 1e-6
    return _project((stack * trust[..., None, None]).sum(0) / trust.sum(0)[..., None, None])


def _yaw(matrix):
    return np.array([[np.cos(matrix), 0, np.sin(matrix)], [0, 1, 0],
                     [-np.sin(matrix), 0, np.cos(matrix)]])


def align(primary, other):
    """Turn `other` about the vertical and shift it into the primary's world."""
    mine = _matrices(primary['global_orient'])[:, 0]
    theirs = _matrices(other['global_orient'])[:, 0]
    delta = mine @ theirs.transpose(0, 2, 1)
    # Heading only: the yaw closest to each frame's difference, then their mean.
    angles = np.arctan2(delta[:, 0, 2] - delta[:, 2, 0], delta[:, 0, 0] + delta[:, 2, 2])
    turn = _yaw(np.arctan2(np.sin(angles).mean(), np.cos(angles).mean()))
    moved = dict(other)
    moved['global_orient'] = _vectors((turn @ theirs)[:, None])
    travel = np.asarray(other['transl'], dtype=np.float64) @ turn.T
    shift = np.median(np.asarray(primary['transl'], dtype=np.float64) - travel, axis=0)
    moved['transl'] = travel + shift
    return moved


def blend_travel(trajectories, weights):
    """Median velocity of the trajectories, anchored on their average position."""
    stack = np.asarray(trajectories, dtype=np.float64)
    base = np.asarray(weights, dtype=np.float64)
    if len(stack) == 1:
        return stack[0]
    velocity = np.diff(stack, axis=1)
    if len(stack) == 2:
        step = np.average(velocity, axis=0, weights=base)
    else:
        step = np.median(velocity, axis=0)
    path = np.concatenate([np.zeros((1, 3)), np.cumsum(step, axis=0)])
    offset = np.average(stack, axis=0, weights=base) - path
    # Slow correction towards the mean position keeps integration from drifting.
    return path + gaussian_filter1d(offset, 15.0, axis=0, mode='nearest')


def fuse(sources):
    """`sources` maps model name to its parameters; 'exmr' is the primary."""
    if 'exmr' not in sources:
        raise ValueError('Fusion needs the ExMR reconstruction.')
    primary = sources['exmr']
    frames = len(primary['transl'])
    usable = {}
    for name, params in sources.items():
        if len(params['transl']) != frames:
            raise ValueError(f'{name} has {len(params["transl"])} frames, ExMR has {frames}. '
                             'Reconstruct every model over the same range.')
        usable[name] = params if name == 'exmr' else align(primary, params)
    weights = [WEIGHTS.get(name, 0.5) for name in usable]
    result = {key: np.asarray(value) for key, value in primary.items()}
    for key in ROTATION_KEYS:
        have = [name for name, params in usable.items()
                if key in params and np.asarray(params[key]).shape == np.asarray(primary.get(key, ())).shape]
        if key not in primary or len(have) < 2:
            continue
        stack = [_matrices(usable[name][key]) for name in have]
        fused = blend_rotations(stack, [WEIGHTS.get(name, 0.5) for name in have])
        result[key] = _vectors(fused).astype(np.asarray(primary[key]).dtype)
    travel = blend_travel([usable[name]['transl'] for name in usable], weights)
    result['transl'] = travel.astype(np.asarray(primary['transl']).dtype)
    return result


def report(sources, result):
    """How far each model was from the fused motion, for the log."""
    fused = _matrices(result['body_pose'])
    lines = {}
    for name, params in sources.items():
        angle = np.degrees(_angle(_matrices(params['body_pose']), fused))
        lines[name] = dict(mean_degrees=round(float(angle.mean()), 2),
                           max_degrees=round(float(angle.max()), 1))
    return lines
