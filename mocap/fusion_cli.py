"""Run every model over one clip and fuse them, with the CLI's own stages."""
import json
from pathlib import Path

from . import project_workspace as workspace
from .storage import atomic_json

OTHERS = ('flowhmr', 'gvhmr')


def _step(argv, report):
    from .cli import parser
    from .cli_workflows import execute
    result = execute(parser().parse_args(argv), report)
    if result.get('failed'):
        raise ValueError(f'{argv[0]} failed: {result}')
    return result


def run(args, report):
    from . import fusion_take
    from .cli_workflows import missing_models
    from .motion_tools import MOTION_TOOLS

    video = Path(args.video).resolve(strict=True)
    span = []
    for name in ('start', 'end'):
        if getattr(args, name) is not None:
            span += [f'--{name}', str(getattr(args, name))]
    models, skipped = ['exmr'], {}
    absent = missing_models(MOTION_TOOLS['exmr'].stages(correction=True), tool='exmr')
    if absent:
        raise ValueError('Fusion needs ExMR. Prepare these models in Model Manager: ' + ', '.join(absent))
    for model in OTHERS:
        absent = missing_models(MOTION_TOOLS[model].stages(), tool=model)
        if absent:
            skipped[model] = 'missing models: ' + ', '.join(absent)
        else:
            models.append(model)
    if len(models) < 2:
        raise ValueError('Fusion needs at least one of FlowHMR or GVHMR besides ExMR. '
                         + '; '.join(f'{k}: {v}' for k, v in skipped.items()))
    if args.dry_run:
        return dict(dry_run=True, models=models, skipped=skipped)

    target = ['--project', str(args.project)] if args.project is not None else []
    takes, root = {}, None
    for number, model in enumerate(models, 1):
        report(f'Fusion {number}/{len(models)}: {MOTION_TOOLS[model].label} reconstruction')
        argv = ['reconstruct', str(video), '--model', model, '--no-correction', *span, *target]
        if model == 'gvhmr':
            # HandFlow and FootMR give this take its fingers and its feet.
            extras = [flag for flag, stage in (('--footmr', 'footmr'), ('--handflow', 'handflow'))
                      if not missing_models([stage], tool=model)]
            argv += ['--htd', *extras]
        try:
            project = Path(_step(argv, report)['project'])
        except (ValueError, OSError, RuntimeError) as error:
            if model == 'exmr':
                raise
            skipped[model] = str(error)
            report(f'Fusion: {model} failed and is left out: {error}')
            continue
        takes[model] = project
        if root is None:
            root = workspace.root_for(project)
            target = ['--project', str(root)]
    if len(takes) < 2:
        raise ValueError('No second reconstruction succeeded: '
                         + '; '.join(f'{k}: {v}' for k, v in skipped.items()))

    report('Fusion: combining the reconstructions')
    agreement = fusion_take.build(takes)
    exmr = takes['exmr']
    result = 'fusion_initial'
    if args.correction is not False:
        report('Fusion: foot lock and body contact correction')
        _step(['correct', str(root), '--model', 'exmr', '--result', result, '--foot-lock',
               '--body-contact'], report)
        result = 'corrected_fusion_initial'
    else:
        # No correction: the preview and rig still have to be prepared.
        from .cli_runner import run_worker
        from .cli_workflows import environment
        run_worker('export', ['--project', str(exmr), '--result', result], environment('auto', False), report)
    # Reopening the take shows the fused motion, not the plain ExMR one.
    path = exmr / 'project.json'
    state = json.loads(path.read_text(encoding='utf-8'))
    state['pipeline'] = {**state.get('pipeline', {}), 'result': result}
    atomic_json(path, state)
    face = None
    if args.face:
        report('Fusion: face tracking')
        try:
            _step(['face', 'track', str(root), '--model', 'exmr'], report)
            face = 'tracked'
        except (ValueError, OSError, RuntimeError, KeyError) as error:
            face = f'skipped: {error}'
    return dict(project=str(exmr), workspace=str(root), result=result, models=sorted(takes),
                skipped=skipped, agreement=agreement, face=face)
