"""Read each model's committed take and store the fused motion in the ExMR take."""
import json
from pathlib import Path

import numpy as np

from .fusion import ROTATION_KEYS, _matrices, _vectors, blend_rotations, fuse, report
from .result_artifacts import file_stat
from .storage import atomic_json

RESULT = 'fusion_initial'
RECEIPT = 'fusion.json'
# Ankle and toe joints in the 21-joint body pose; FootMR is trained for these.
FOOT_JOINTS = (6, 7, 9, 10)
PARAMETERS = ('global_orient', 'body_pose', 'betas', 'transl', 'left_hand_pose', 'right_hand_pose')


def _load(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)


def _numpy(value):
    return np.asarray(value.detach().cpu().numpy() if hasattr(value, 'detach') else value)


def _smpl(record, hand_mean):
    """SMPL-layout parameters from a saved result of any of the three models."""
    if 'smpl_params_global' in record:
        params = record['smpl_params_global']
        return {key: _numpy(params[key]) for key in PARAMETERS if key in params}
    # FlowHMR stores 6D joint rotations: 22 body joints, then 15 per hand.
    six = _numpy(record['rot6d'])[0].reshape(-1, record['rot6d'].shape[2], 3, 2).astype(np.float64)
    first = six[..., 0] / np.linalg.norm(six[..., 0], axis=-1, keepdims=True)
    second = six[..., 1] - (first * six[..., 1]).sum(-1, keepdims=True) * first
    second /= np.linalg.norm(second, axis=-1, keepdims=True)
    matrices = np.stack((first, second, np.cross(first, second)), axis=-1)
    vectors = _vectors(matrices).reshape(len(six), -1, 3)
    params = dict(global_orient=vectors[:, 0], body_pose=vectors[:, 1:22].reshape(len(six), -1),
                  transl=_numpy(record['trans'])[0])
    if vectors.shape[1] >= 52 and hand_mean is not None:
        # Stored hands are relative to the body model's mean hand, as ExMR's are.
        for side, start, mean in (('left', 22, hand_mean[0]), ('right', 37, hand_mean[1])):
            params[side + '_hand_pose'] = vectors[:, start:start + 15].reshape(len(six), -1) - mean
    return params


def _hand_means():
    from .models import BY_KEY
    with np.load(BY_KEY['smplx'].path, allow_pickle=True) as data:
        return (np.asarray(data['hands_meanl']).reshape(45), np.asarray(data['hands_meanr']).reshape(45))


def _result_file(project, names):
    for name in names:
        if (project / name).is_file():
            return project / name
    return None


def sources(takes):
    """Which saved file of each take goes into the fusion; `takes` maps model to folder."""
    found = {}
    exmr = _result_file(takes['exmr'], ('hmr4d_results.pt',))
    if exmr is None:
        raise ValueError('Reconstruct the ExMR take first.')
    found['exmr'] = exmr
    if 'flowhmr' in takes:
        found['flowhmr'] = _result_file(takes['flowhmr'], ('hmr4d_results.pt',))
    if 'gvhmr' in takes:
        project = takes['gvhmr']
        found['gvhmr'] = _result_file(project, ('handflow_initial.pt', 'hmr4d_results.pt'))
        found['footmr'] = _result_file(project, ('handflow_footmr_initial.pt', 'footmr_initial.pt'))
    return {name: path for name, path in found.items() if path is not None}


def apply_feet(fused, foot):
    """Take ankles and toes mostly from FootMR, fading where it disagrees."""
    body = _matrices(fused['body_pose'])
    feet = _matrices(foot['body_pose'])
    joints = list(FOOT_JOINTS)
    body[:, joints] = blend_rotations([body[:, joints], feet[:, joints]], [1.0, 2.0])
    fused['body_pose'] = _vectors(body).astype(fused['body_pose'].dtype)


def build(takes):
    """Fuse the takes and commit the result into the ExMR take folder."""
    import torch
    from .engines import save_tensor
    files = sources(takes)
    mean = _hand_means()
    loaded = {name: _smpl(_load(path), mean) for name, path in files.items()}
    foot = loaded.pop('footmr', None)
    fused = fuse(loaded)
    if foot is not None:
        apply_feet(fused, foot)
    project = takes['exmr']
    record = dict(smpl_params_global={key: torch.from_numpy(np.ascontiguousarray(value)).float()
                                      for key, value in fused.items()},
                  source_model='fusion', fused_models=sorted(files))
    save_tensor(record, project / f'{RESULT}.pt')
    summary = report(loaded, fused)
    atomic_json(project / RECEIPT, dict(models=sorted(files), agreement=summary,
                inputs={name: [str(path), file_stat(path)] for name, path in files.items()}))
    atomic_json(project / f'{RESULT}_sources.json',
                {name: file_stat(project / name) for name in ('hmr4d_results.pt', f'{RESULT}.pt', RECEIPT)})
    return summary


def current(project):
    """True while the takes that were fused are unchanged."""
    try:
        record = json.loads((Path(project) / RECEIPT).read_text(encoding='utf-8'))
        return (Path(project) / f'{RESULT}.pt').is_file() and all(
            file_stat(Path(path)) == stat for path, stat in record['inputs'].values())
    except (OSError, ValueError, KeyError, TypeError):
        return False
