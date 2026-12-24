"""Fuse every model over each chosen person, with the CLI's own stages.

A take keeps its video crop and tracking; FlowHMR and GVHMR run on copies of those
inside the take, so every model sees the same person and the same frames.
"""
import json
import shutil
from pathlib import Path

from . import project_workspace as workspace
from .result_artifacts import file_stat
from .storage import atomic_json

OTHERS = ('flowhmr', 'gvhmr')
SCRATCH = 'fusion_models'


def _step(argv, report):
    from .cli import parser
    from .cli_workflows import execute
    result = execute(parser().parse_args(argv), report)
    if result.get('failed'):
        raise ValueError(f'{argv[0]} failed: {result}')
    return result


def _settings(video, model):
    """The stages, options and environment the CLI would use for this model."""
    from .cli import parser
    from .cli_workflows import chosen_settings, environment, missing_models, stage_settings
    argv = ['reconstruct', str(video), '--model', model, '--no-correction']
    if model == 'gvhmr':
        # HandFlow and FootMR give this model its fingers and its feet.
        argv += ['--htd', *[flag for flag, stage in (('--footmr', 'footmr'), ('--handflow', 'handflow'))
                            if not missing_models([stage], tool=model)]]
    from .flow_soma import cli as soma
    args = parser().parse_args(argv)
    stages, kind, flow = stage_settings(args, {}, False)
    if flow is not None:
        soma.configure(args, flow)
    exmr, _, compute = chosen_settings(args, {}, result=kind)
    env = environment(compute, exmr, flow)
    if flow:
        env['RGB_MOCAP_FLOW_CAMERA_MODEL'] = flow['camera_model']
    absent = missing_models([stage for stage in stages if stage != 'track'], tool=model,
                            camera_model=(flow or {}).get('camera_model'))
    return stages, kind, flow, env, absent


def _scratch(take, model, flow):
    """A model-specific copy of the take's inputs; reused while the tracking is unchanged."""
    folder = take / SCRATCH / model
    stamp = folder / 'inputs.json'
    inputs = {name: file_stat(take / name) for name in ('input.mp4', 'tracking.npz')}
    try:
        if json.loads(stamp.read_text(encoding='utf-8')) == inputs:
            return folder
    except (OSError, ValueError):
        pass
    import numpy as np
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    for name in inputs:
        shutil.copy2(take / name, folder / name)
    # The pinhole intrinsics that tracking writes beside its boxes.
    with np.load(take / 'tracking.npz', allow_pickle=False) as tracking:
        torch.save({'K': torch.from_numpy(tracking['K'])}, folder / 'camera.pt')
    state = json.loads((take / 'project.json').read_text(encoding='utf-8'))
    for key in ('workspace_root', 'people_root', 'correction', 'exmr_options', 'flow_options'):
        state.pop(key, None)
    state.update(stages={}, pipeline={'model': model})
    if flow:
        state['flow_options'] = flow
    atomic_json(folder / 'project.json', state)
    atomic_json(stamp, inputs)
    return folder


def _reconstruct(take, model, settings, report):
    from .cli_runner import run_worker
    stages, kind, flow, env, _ = settings
    folder = _scratch(take, model, flow)
    for stage in stages:
        if stage not in ('track', 'export', 'correct'):
            run_worker(stage, ['--project', str(folder), '--result', kind]
                       if stage in ('footmr', 'handflow', 'flow_export') else ['--project', str(folder)],
                       env, report)
    return folder


def _people_takes(video, root, group, args, report):
    """The ExMR take of each chosen person for this trim, reconstructing the missing ones."""
    from .cli_runner import run_worker
    from .cli_workflows import one_event, prepare_people_scene, video_range
    from .correction_settings import correction_options
    from .people_store import safe_child
    from .workflow_jobs import person_jobs, take_jobs

    state = json.loads((root / 'project.json').read_text(encoding='utf-8'))
    first, last = video_range(video, args.start, args.end, state.get('start', 0.0) if args.start is None else 0.0)
    wanted = set(args.person or [p['id'] for p in group['people'] if p.get('checked')])
    people = [p for p in group['people'] if p['id'] in wanted]
    if not people or len(people) != len(wanted):
        raise ValueError('Check at least one found person for Fusion Capture.')
    settings = _settings(video, 'exmr')
    stages, kind, _, env, _ = settings
    takes, missing = {}, []
    for person in people:
        for take in person.get('takes', []):
            folder = safe_child(root, take['project'])
            manifest = json.loads((folder / 'project.json').read_text(encoding='utf-8'))
            if abs(manifest['start'] - first) < .05 and abs(manifest['end'] - last) < .05:
                takes[person['id']] = folder
                break
        if person['id'] not in takes:
            missing.append(person['id'])
    if missing:
        correction = correction_options(state.get('correction', {}))
        for stage, arguments in person_jobs(root, missing, first, last, state, kind, correction):
            event = one_event(run_worker(stage, arguments, env, report), 'person_prepared')
            for path in event['projects']:
                takes[int(arguments[arguments.index('--person-id') + 1])] = Path(path).resolve()
    for folder in takes.values():
        if not (folder / 'hmr4d_results.pt').is_file():
            report(f'Fusion: ExMR reconstruction of {folder.parent.parent.name}')
            for stage, arguments in take_jobs([folder], [s for s in stages if s != 'track'], kind)[0]:
                run_worker(stage, arguments, env, report)
    prepare_people_scene(root, env, report)
    return takes


def run(args, report):
    from . import fusion_take
    from .cli_runner import run_worker
    from .cli_workflows import environment, missing_models
    from .motion_tools import MOTION_TOOLS
    from .people_store import load_people, root_for

    video = Path(args.video).resolve(strict=True)
    absent = missing_models(MOTION_TOOLS['exmr'].stages(correction=True), tool='exmr')
    if absent:
        raise ValueError('Fusion needs ExMR. Prepare these models in Model Manager: ' + ', '.join(absent))
    settings, skipped = {}, {}
    for model in OTHERS:
        found = _settings(video, model)
        if found[-1]:
            skipped[model] = 'missing models: ' + ', '.join(found[-1])
        else:
            settings[model] = found
    if not settings:
        raise ValueError('Fusion needs at least one of FlowHMR or GVHMR besides ExMR. '
                         + '; '.join(f'{k}: {v}' for k, v in skipped.items()))
    if args.dry_run:
        return dict(dry_run=True, models=['exmr', *settings], skipped=skipped)

    root = group = None
    if args.project is not None and Path(args.project).is_dir():
        try:
            root = root_for(workspace.model_project(Path(args.project), 'exmr', fps_mode='default'))
        except (ValueError, OSError):
            root = None
        group = load_people(root) if root is not None else None
    if group is not None:
        takes = _people_takes(video, root, group, args, report)
    else:
        report('Fusion: ExMR reconstruction')
        argv = ['reconstruct', str(video), '--model', 'exmr', '--no-correction']
        for name in ('start', 'end'):
            if getattr(args, name) is not None:
                argv += [f'--{name}', str(getattr(args, name))]
        if args.project is not None:
            argv += ['--project', str(args.project)]
        exmr = Path(_step(argv, report)['project'])
        root, takes = workspace.root_for(exmr), {1: exmr}

    agreement, used = {}, set()
    for number, (person, take) in enumerate(sorted(takes.items()), 1):
        label = f'person {person} ({number}/{len(takes)})'
        fused = {'exmr': take}
        for model, found in settings.items():
            report(f'Fusion: {MOTION_TOOLS[model].label} for {label}')
            try:
                fused[model] = _reconstruct(take, model, found, report)
            except (ValueError, OSError, RuntimeError, KeyError) as error:
                skipped[model] = str(error)
                report(f'Fusion: {model} failed and is left out: {error}')
        if len(fused) < 2:
            raise ValueError('No second reconstruction succeeded: '
                             + '; '.join(f'{k}: {v}' for k, v in skipped.items()))
        report(f'Fusion: combining {label}')
        agreement[person] = fusion_take.build(fused)
        used.update(fused)

    result = 'fusion_initial'
    if args.correction is not False:
        report('Fusion: foot lock and body contact correction')
        argv = ['correct', str(root), '--model', 'exmr', '--result', result, '--foot-lock', '--body-contact']
        if group is not None:
            argv += [value for take in takes.values() for value in ('--take', take.resolve().relative_to(Path(root).resolve()).as_posix())]
        _step(argv, report)
        result = 'corrected_fusion_initial'
    else:
        # No correction: the preview and rig still have to be prepared.
        for take in takes.values():
            run_worker('export', ['--project', str(take), '--result', result], environment('auto', False), report)
    # Reopening a take shows the fused motion, not the plain ExMR one.
    for take in takes.values():
        path = take / 'project.json'
        state = json.loads(path.read_text(encoding='utf-8'))
        state['pipeline'] = {**state.get('pipeline', {}), 'result': result}
        atomic_json(path, state)
    face = None
    if args.face:
        report('Fusion: face tracking')
        try:
            argv = ['face', 'track', str(root), '--model', 'exmr']
            if group is not None:
                argv += [value for person in takes for value in ('--person', str(person))]
            _step(argv, report)
            face = 'tracked'
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            face = f'skipped: {error}'
    project = root if group is not None else next(iter(takes.values()))
    return dict(project=str(project), workspace=str(root), result=result, models=sorted(used),
                skipped=skipped, people=sorted(takes), agreement=agreement, face=face)
