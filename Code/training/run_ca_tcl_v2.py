"""Seven-method validation comparison with CA-TCL v2 tuning. --plan is read-only.

The module is standard-library-only at import time so orchestration can be tested
with a synthetic backend without PyTorch, images, training or inference.
"""
import argparse
import copy
import csv
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import uuid
from lib.v2_pipeline_state import (PROTOCOL, atomic_json, digest, identity,
                                   immutable_json, latest_checkpoint, compact_completed_recovery, read_json,
                                   workspace_lock)

ROOT = Path(__file__).resolve().parent
SEEDS = (17, 42, 123)
VARIANTS = ('ee_only', 'ee_order', 'full')
METHODS = ('no_pretraining', 'ssl', 'essl', 'tessl', *VARIANTS)
METHOD_LABELS = {'no_pretraining': 'No Pretraining', 'ssl': 'SSL', 'essl': 'E-SSL',
                 'tessl': 'TE-SSL', 'ee_only': 'CA-EE v2',
                 'ee_order': 'CA-EE-ORDER v2', 'full': 'CA-TCL v2'}
TEMPLATE_FILES = {'pretrain':'config_oai_tessl_pretrain.yaml',
                  'ssl_pretrain':'config_oai_ssl_pretrain.yaml',
                  'essl_pretrain':'config_oai_essl_pretrain.yaml',
                  'downstream':'config_oai_tessl.yaml',
                  'no_pretraining_downstream':'config_oai_nopretrain.yaml',
                  'ssl_downstream':'config_oai_ssl.yaml',
                  'essl_downstream':'config_oai_essl.yaml'}
CANDIDATES = ((1., 1., 1.), (.25, 1., 1.), (1., .25, 1.), (1., 1., .25))
METRICS = ('cindex', 'ctd', 'ibs')
POLICY = {'protocol': PROTOCOL, 'workflow': 'seven_methods_v1',
          'seeds': list(SEEDS), 'variants': list(VARIANTS),
          'methods': [METHOD_LABELS[m] for m in METHODS],
          'candidates': [list(x) for x in CANDIDATES], 'tuning_seed': 17,
          'max_epochs_per_stage': 120, 'patience': 15, 'min_delta': 1e-4,
          'selection': 'Pareto eligible; minimum sum of midranks(C descending, IBS ascending); then minimum worst rank, higher C, lower IBS, grid order',
          'ibs': 'uncalibrated; existing fixed 1..95 month grid; training IPCW',
          'expected_training_jobs': 45, 'expected_pretraining_jobs': 21,
          'expected_downstream_jobs': 24, 'expected_validation_inference_jobs': 24,
          'final_method_seed_results': 21,
          'test_access': False}


def checked_metrics(metrics):
    for key in METRICS:
        value = metrics.get(key)
        if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'Invalid {key}: {value}')
    return {key: float(metrics[key]) for key in METRICS}


def choose_coefficients(rows):
    if len(rows) != len(CANDIDATES):
        raise ValueError('All predeclared candidates must finish; no selective omission')
    values = [checked_metrics(row) for row in rows]
    def ranks(key, descending):
        data = [(-r[key] if descending else r[key]) for r in values]
        return [1 + sum(x < v for x in data) + (sum(x == v for x in data)-1)/2 for v in data]
    rc, rb = ranks('cindex', True), ranks('ibs', False)
    eligible = []
    for i, a in enumerate(values):
        dominated = any(b['cindex'] >= a['cindex'] and b['ibs'] <= a['ibs'] and
                        (b['cindex'] > a['cindex'] or b['ibs'] < a['ibs']) for b in values)
        if not dominated:
            eligible.append(i)
    winner = min(eligible, key=lambda i: (rc[i]+rb[i], max(rc[i], rb[i]),
                                          -values[i]['cindex'], values[i]['ibs'], i))
    return {'candidate_index': winner, 'coefficients': list(CANDIDATES[winner]),
            'rule': POLICY['selection'], 'test_used': False,
            'candidates': [dict(rows[i], c_rank=rc[i], ibs_rank=rb[i], pareto_eligible=i in eligible)
                           for i in range(len(rows))]}


def validate_templates(templates):
    """Fail rather than silently reconcile scientifically different baselines."""
    def canonical_downstream(cfg):
        cfg = copy.deepcopy(cfg)
        cfg.pop('seed', None); cfg.pop('output_folder', None)
        cfg['training_parameters'].pop('pretrain', None)
        cfg['model'].setdefault('use_clinical', True)
        return cfg
    reference = canonical_downstream(templates['downstream'])
    for key in ('no_pretraining_downstream', 'ssl_downstream', 'essl_downstream'):
        if canonical_downstream(templates[key]) != reference:
            raise ValueError(f'Downstream protocol differs: {key}; resolve explicitly before comparing methods')
    ref_pre = templates['pretrain']
    for key, expected in [('pretrain','TESSL'),('ssl_pretrain','self'),('essl_pretrain','supervised')]:
        cfg = templates[key]
        if cfg['training_parameters']['paradigm'] != 'Contrastive' or cfg['training_parameters']['contrastive_type'] != expected:
            raise ValueError(f'Unexpected baseline objective: {key}')
        for field in ('data', 'optimizer'):
            if cfg[field] != ref_pre[field]:
                raise ValueError(f'Pretraining settings differ: {key}/{field}')
        model = dict(cfg['model'], use_clinical=cfg['model'].get('use_clinical', True))
        ref_model = dict(ref_pre['model'], use_clinical=ref_pre['model'].get('use_clinical', True))
        if model != ref_model or cfg['training_parameters']['accum_iter'] != ref_pre['training_parameters']['accum_iter']:
            raise ValueError(f'Pretraining architecture/accumulation differs: {key}')


def make_config(templates, root, variant, seed, coefficients, part, pretrained=None):
    if variant not in METHODS or part not in ('pretrain','downstream'):
        raise ValueError('Unknown method or training stage')
    if variant == 'no_pretraining' and (part == 'pretrain' or pretrained is not None):
        raise ValueError('No Pretraining cannot consume a pretrained encoder')
    template = {'ssl':'ssl_pretrain', 'essl':'essl_pretrain'}.get(variant, 'pretrain') if part == 'pretrain' else 'downstream'
    cfg = copy.deepcopy(templates[template])
    cfg['seed'] = seed
    cfg['output_folder'] = f'ca_tcl_v2_auto/{variant}_{part}_{seed}'
    cfg['model'].setdefault('use_clinical', True)
    cfg['data'].pop('test_csv', None)
    cfg['data']['train_csv'] = str(Path(root)/'splits_patch1_clean/train.csv')
    cfg['data']['val_csv'] = str(Path(root)/'splits_patch1_clean/val.csv')
    cfg['training_parameters'].update(epochs=120, early_stopping_patience=15,
                                      early_stopping_min_delta=1e-4)
    if part == 'pretrain':
        cfg['training_parameters']['pretrain'] = None
        if variant in VARIANTS:
            alpha, beta, gamma = coefficients
            cfg['training_parameters'].update(paradigm='Contrastive', contrastive_type='CATCL_V2',
                ca_variant=variant, alpha=alpha, beta=beta, survival_weight=gamma,
                temporal_tau=24., temperature=.07, baseline_boundaries=[12.,24.,36.,48.,60.,72.,84.,96.],
                event_stratified_batches=True, mask_near_events=True)
    else:
        # Keep the shared CoxReg objective and its own alpha/beta unchanged.
        cfg['training_parameters']['pretrain'] = str(pretrained) if pretrained is not None else None
    return cfg


def validate_checkpoint_kind(keys, cfg):
    names = [key.removeprefix('module.') for key in keys]
    if any(key.startswith('ca_risk_head.') for key in names):
        raise RuntimeError('V1 CA checkpoint is not an eligible seven-method artifact')
    has_v2_head = any(key.startswith('ca_survival_head.') for key in names)
    parameters = cfg['training_parameters']
    expects_v2 = parameters['paradigm'] == 'Contrastive' and parameters.get('contrastive_type') == 'CATCL_V2'
    if has_v2_head != expects_v2:
        raise RuntimeError('Wrong baseline/v2/downstream checkpoint type')


def require_drive_output(out, drive_root):
    out, drive_root = Path(out).resolve(), Path(drive_root).resolve()
    if not os.path.ismount(drive_root):
        raise ValueError(f'Google Drive must already be mounted at {drive_root}')
    if out == drive_root or not out.is_relative_to(drive_root):
        raise ValueError('--out must be a dedicated directory inside mounted Google Drive')
    return out


class Workflow:
    def __init__(self, root, out, templates, backend, manifest):
        self.root, self.out = Path(root), Path(out)
        self.templates, self.backend = templates, backend
        self.run_identity = identity(manifest)
        self.active = 'initializing'
        self.out.mkdir(parents=True, exist_ok=True)
        manifest_path = self.out/'manifest.json'
        if not manifest_path.exists():
            unexpected = [p for p in self.out.iterdir() if p.name not in ('.pipeline.lock', 'manifest.json.tmp')]
            if unexpected:
                raise RuntimeError('Refusing existing unversioned output directory; choose a new --out')
        immutable_json(manifest_path, manifest)

    def stage(self, run_key, variant, seed, coefficients, part, pretrained=None):
        name = f'{run_key}_{part}'
        self.active = name
        stage = self.out/'checkpoints'/name
        cfg = make_config(self.templates, self.root, variant, seed, coefficients, part, pretrained)
        provenance = {'run_identity': self.run_identity, 'name': name, 'config': cfg,
                      'encoder_sha256': digest(pretrained) if pretrained else None}
        sid = identity(provenance)
        config_path = self.out/'configs'/f'{name}.json'  # JSON is valid YAML for train.py
        immutable_json(config_path, cfg)
        immutable_json(stage/'request.json', provenance)
        receipt = stage/'verified.json'
        if receipt.exists():
            saved = read_json(receipt)
            if saved['stage_identity'] != sid:
                raise RuntimeError(f'Incompatible stage receipt: {name}')
            current = self.backend.verify_training(stage, cfg, sid)
            if saved['artifacts'] != current:
                raise RuntimeError(f'Completed stage is corrupted or changed: {name}')
            print('VERIFIED SKIP', name, flush=True)
        else:
            if not (stage/'training_complete.json').exists():
                print('TRAIN/RESUME', name, flush=True)
                self.backend.train(stage, config_path, cfg, sid)
            artifacts = self.backend.verify_training(stage, cfg, sid)
            atomic_json(receipt, {'stage_identity': sid, 'artifacts': artifacts})
        if isinstance(self.backend, RealBackend):
            compact_completed_recovery(stage, sid)
        return stage/'best_model.pt', config_path

    def evaluation(self, run_key, seed, checkpoint, config_path):
        self.active = f'{run_key}_validation'
        base = self.out/'predictions'/run_key
        request = {'run_identity': self.run_identity, 'seed': seed, 'split': 'val',
                   'checkpoint_sha256': digest(checkpoint), 'config_sha256': digest(config_path)}
        receipt = base/'verified.json'
        if receipt.exists():
            saved = read_json(receipt)
            if saved['request'] != request:
                raise RuntimeError('Validation provenance changed')
            attempt = base/saved['attempt']
            result = self.backend.verify_evaluation(attempt, seed)
            if result != saved['result']:
                raise RuntimeError(f'Completed validation artifacts changed: {base}')
            return checked_metrics(result['metrics'])
        base.mkdir(parents=True, exist_ok=True)
        # Recover finished-but-unsealed inference; preserve all partial attempts.
        for attempt in sorted(base.glob('attempt_*')):
            try:
                if read_json(attempt/'request.json') != request:
                    raise RuntimeError('Foreign validation attempt')
                result = self.backend.verify_evaluation(attempt, seed)
            except (OSError, ValueError, KeyError) as exc:
                print('INCOMPLETE validation retained:', attempt, str(exc), flush=True)
                continue
            break
        else:
            attempt = base/f'attempt_{uuid.uuid4().hex}'
            immutable_json(attempt/'request.json', request)
            self.backend.evaluate(attempt, seed, checkpoint, config_path)
            result = self.backend.verify_evaluation(attempt, seed)
        atomic_json(receipt, {'request': request, 'attempt': attempt.name, 'result': result})
        return checked_metrics(result['metrics'])

    def run_model(self, key, variant, seed, coefficients):
        pre = None
        if variant != 'no_pretraining':
            pre, _ = self.stage(key, variant, seed, coefficients, 'pretrain')
        checkpoint, config = self.stage(key, variant, seed, coefficients, 'downstream', pre)
        metrics = self.evaluation(key, seed, checkpoint, config)
        weights = coefficients if variant in VARIANTS else (None, None, None)
        return {'run_key': key, 'method_key': variant, 'method': METHOD_LABELS[variant],
                'variant': variant if variant in VARIANTS else None, 'seed': seed,
                'alpha': weights[0], 'beta': weights[1], 'gamma': weights[2], **metrics}

    def run(self):
        tuning = [self.run_model(f'tune_c{i}_seed17', 'full', 17, c) for i, c in enumerate(CANDIDATES)]
        selection = choose_coefficients(tuning)
        immutable_json(self.out/'selection.json', selection)
        chosen = selection['coefficients']
        print('LOCKED coefficients using validation only:', chosen, flush=True)
        rows = []
        for seed in SEEDS:
            for variant in METHODS:
                if seed == 17 and variant == 'full':
                    row = dict(tuning[selection['candidate_index']], reused_tuning_run=True)
                else:
                    row = dict(self.run_model(f'main_{variant}_seed{seed}', variant, seed,
                                             chosen if variant in VARIANTS else None), reused_tuning_run=False)
                rows.append(row)
                atomic_json(self.out/'progress.json', {'selected': chosen, 'finished_main_runs': rows})
        summary, comparison = [], []
        for variant in METHODS:
            group = [r for r in rows if r['method_key'] == variant]
            if {r['seed'] for r in group} != set(SEEDS) or len(group) != len(SEEDS):
                raise RuntimeError(f'Incomplete/duplicate seed results: {variant}')
            table_row = {'method': METHOD_LABELS[variant], 'n_seeds': len(group)}
            for metric in METRICS:
                data = [r[metric] for r in group]
                mean, sd = statistics.mean(data), statistics.stdev(data)
                summary.append({'method': METHOD_LABELS[variant], 'method_key': variant,
                                'metric': metric, 'n_seeds': len(data), 'mean': mean, 'sample_sd': sd})
                table_row[metric+'_mean'] = mean
                table_row[metric+'_sd'] = sd
                table_row[metric+'_mean_sd'] = f'{mean:.4f} ± {sd:.4f}'
            comparison.append(table_row)
        immutable_json(self.out/'validation_runs.json', rows)
        immutable_json(self.out/'summary.json', summary)
        immutable_json(self.out/'comparison.json', comparison)
        markdown = '| Method | C-index (mean ± SD) | C-td (mean ± SD) | IBS (mean ± SD) |\n|---|---:|---:|---:|\n'
        markdown += ''.join('| '+r['method']+' | '+' | '.join(r[m+'_mean_sd'] for m in METRICS)+' |\n' for r in comparison)
        markdown += '\nValidation only; three seeds; sample SD (ddof=1). Full/17 was used for coefficient selection.\n'
        table_path = self.out/'comparison.md'
        if table_path.exists() and table_path.read_text(encoding='utf-8') != markdown:
            raise RuntimeError('Comparison table changed or is incomplete')
        if not table_path.exists():
            tmp = table_path.with_suffix('.tmp'); tmp.write_text(markdown, encoding='utf-8'); os.replace(tmp, table_path)
        for filename, data in [('validation_runs.csv', rows), ('summary.csv', summary),
                               ('comparison.csv', comparison), ('tuning.csv', selection['candidates'])]:
            destination = self.out/filename
            buffer = io.StringIO(newline='')
            writer = csv.DictWriter(buffer, fieldnames=list(data[0]))
            writer.writeheader(); writer.writerows(data)
            expected = buffer.getvalue().encode('utf-8')
            if destination.exists():
                if destination.read_bytes() != expected:
                    raise RuntimeError(f'Consolidated CSV changed or is incomplete: {destination}')
            else:
                tmp = destination.with_suffix('.tmp')
                tmp.write_bytes(expected)
                os.replace(tmp, destination)
        complete = {'protocol': PROTOCOL, 'run_identity': self.run_identity,
                    'artifacts': {p: digest(self.out/p) for p in
                                  ('selection.json','validation_runs.json','summary.json','validation_runs.csv','summary.csv',
                                   'comparison.json','comparison.csv','comparison.md','tuning.csv')}}
        immutable_json(self.out/'COMPLETE.json', complete)
        return rows, summary


class RealBackend:
    def __init__(self, root, out):
        self.root, self.out = Path(root), Path(out)

    def command(self, args, log, env=None):
        log.parent.mkdir(parents=True, exist_ok=True)
        process_env = os.environ.copy()
        process_env.update(env or {})
        process_env['PYTHONPATH'] = str(self.root)+os.pathsep+process_env.get('PYTHONPATH', '')
        with log.open('x', encoding='utf-8') as stream:
            process = subprocess.Popen([str(x) for x in args], cwd=self.root, env=process_env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                for line in process.stdout:
                    print(line, end='', flush=True); stream.write(line); stream.flush()
                code = process.wait()
            except BaseException:
                process.terminate(); process.wait()
                raise
        if code:
            raise RuntimeError(f'Subprocess failed ({code}); see {log}')

    def train(self, stage, config_path, cfg, sid):
        # Verify recovery receipt before starting a GPU process.
        latest_checkpoint(stage, sid)
        attempt = uuid.uuid4().hex
        self.command([sys.executable, '-u', 'train.py', '--config', config_path],
                     self.out/'logs'/f'{stage.name}_{attempt}.log',
                     {'JAMIA_CHECKPOINT_DIR': str(stage.parent), 'JAMIA_STAGE_NAME': stage.name,
                      'CA_V2_PIPELINE_ID': sid,
                      'CA_V2_PIPELINE_EXP_DIR': str(self.out/'training_outputs'/stage.name/attempt)})

    def verify_training(self, stage, cfg, sid):
        import torch
        complete = read_json(stage/'training_complete.json')
        checkpoint, receipt = latest_checkpoint(stage, sid)
        if checkpoint is None or complete['protocol'] != PROTOCOL or complete['stage_identity'] != sid or complete['checkpoint_sha256'] != receipt['sha256']:
            raise RuntimeError(f'Invalid training completion receipt: {stage}')
        if digest(stage/'best_model.pt') != complete['best_sha256']:
            raise RuntimeError(f'Best checkpoint corrupted: {stage}')
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if state.get('protocol_version') != PROTOCOL+'_'+sid or state.get('pipeline_identity') != sid or state['epoch'] != receipt['epoch']:
            raise RuntimeError('Checkpoint/config protocol mismatch')
        for key in ('optimizer_state_dict','torch_rng_state','numpy_rng_state','python_rng_state','train_generator_state','best_model_state_dict'):
            if key not in state:
                raise RuntimeError(f'Missing resume state: {key}')
        if not state['optimizer_state_dict'].get('param_groups'):
            raise RuntimeError('Missing optimizer parameter groups')
        for key in ('all_train_loss', 'all_val_loss'):
            if len(state.get(key, [])) != state['epoch']+1 or not math.isfinite(state[key][-1]):
                raise RuntimeError(f'Incomplete/nonfinite epoch history: {key}')
        score = state['best_loss'] if cfg['training_parameters']['paradigm'] == 'Contrastive' else state['best_C']
        if not math.isfinite(score[0]) or not 0 <= score[1] <= state['epoch']:
            raise RuntimeError('No valid selected checkpoint')
        best = torch.load(stage/'best_model.pt', map_location='cpu', weights_only=True)
        if set(best) != set(state['best_model_state_dict']) or not best:
            raise RuntimeError('Incomplete best-model state')
        if set(best) != set(state['model_state_dict']):
            raise RuntimeError('Current and best model architectures differ')
        for key, tensor in best.items():
            current = state['model_state_dict'][key]
            if tensor.shape != current.shape or not torch.isfinite(current).all() or not torch.isfinite(tensor).all() or not torch.equal(tensor, state['best_model_state_dict'][key]):
                raise RuntimeError(f'Invalid/uncommitted best-model tensor: {key}')
        validate_checkpoint_kind(best, cfg)
        return {'checkpoint_sha256': receipt['sha256'], 'best_sha256': complete['best_sha256'], 'epoch': receipt['epoch']}

    def evaluate(self, attempt, seed, checkpoint, config, split="val"):
        if split not in ("val", "test"):
            raise ValueError("Invalid evaluation split")
        # Explicit validation path. There is no Test option in this workflow.
        self.command([sys.executable, '-u', 'evaluate_test_cindex_new.py', '--exp', checkpoint.parent,
                      '--config', config, '--seed', seed, '--train_csv', self.root/'splits_patch1_clean/train.csv',
                      '--test_csv', self.root/'splits_patch1_clean'/f'{split}.csv', '--out_dir', attempt],
                     self.out/'logs'/f'validation_{attempt.name}.log')

    def verify_evaluation(self, attempt, seed, split="val"):
        if split not in ("val", "test"):
            raise ValueError("Invalid evaluation split")
        names = [f'test_predictions_seed{seed}.csv', f'test_survival_probabilities_seed{seed}.csv', f'metrics_seed{seed}.json']
        metrics = checked_metrics(read_json(attempt/names[2]))
        with (self.root/'splits_patch1_clean'/f'{split}.csv').open(newline='') as f:
            original = list(csv.DictReader(f))
        with (attempt/names[0]).open(newline='') as f:
            predicted = list(csv.DictReader(f))
        if len(predicted) != len(original):
            raise ValueError('Validation prediction count mismatch')
        for a, b in zip(original, predicted):
            if any(a[k] != b[k] for k in ('id','knee')) or any(float(a[k]) != float(b[k]) for k in ('event_indicator','time_to_event_m')) or not math.isfinite(float(b['log_risk'])):
                raise ValueError('Validation prediction alignment/content mismatch')
        with (attempt/names[1]).open(newline='') as f:
            reader = csv.reader(f); header = next(reader)
            if header[1:] != [str(i) for i in range(len(original))]:
                raise ValueError('Survival columns do not match prediction order')
            previous_time, previous, count = -math.inf, [1.]*len(original), 0
            for row in reader:
                t, values = float(row[0]), [float(x) for x in row[1:]]
                if not math.isfinite(t) or t < 0 or t <= previous_time or len(values) != len(original) or any(not math.isfinite(x) or not 0 <= x <= 1 or x > p+1e-8 for x, p in zip(values, previous)):
                    raise ValueError('Invalid survival curves')
                previous_time, previous, count = t, values, count+1
            if not count:
                raise ValueError('Empty survival curves')
        return {'metrics': metrics, 'sha256': {name: digest(attempt/name) for name in names}}


def preflight(root, image_root):
    if not image_root or not Path(image_root).is_dir():
        raise ValueError('Set OAI_IMAGE_ROOT or --image-root to the existing extracted image directory')
    ids = {}
    for split in ('train','val'):
        with (root/'splits_patch1_clean'/f'{split}.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        ids[split] = {r['id'] for r in rows}
        if not rows or len({(r['id'],r['knee']) for r in rows}) != len(rows):
            raise ValueError(f'Duplicate/empty {split} cohort')
        for r in rows:
            values = [float(r[k]) for k in ('time_to_event_m','event_indicator','baseline_kl','age','sex_male','bmi')]
            if not all(math.isfinite(v) for v in values) or values[0] < 0 or values[1] not in (0,1):
                raise ValueError(f'Invalid {split} metadata')
            raw = r['crop_path_win'].replace('\\','/')
            relative = raw.split('/yolo_cropped_png/', 1)[-1]
            if not (Path(image_root)/relative).is_file() and not Path(r['crop_path_win']).is_file():
                raise FileNotFoundError(f'Missing image in {split}: {relative}')
    if ids['train'] & ids['val']:
        raise ValueError('Participant overlap between training and validation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', help='Fresh v2 directory, or the same directory to resume')
    parser.add_argument('--image-root', default=os.environ.get('OAI_IMAGE_ROOT'))
    parser.add_argument('--drive-root', default='/content/drive', help='Existing Google Drive mount point')
    parser.add_argument('--plan', action='store_true', help='Print fixed budget/policy only; no files or experiments')
    args = parser.parse_args()
    if args.plan:
        print(json.dumps(POLICY, indent=2)); return
    if not args.out:
        parser.error('--out is required')
    out = require_drive_output(args.out, args.drive_root)
    import yaml
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a Colab GPU runtime for the experimental workflow; --plan and synthetic tests remain CPU-only')
    preflight(ROOT, args.image_root)
    os.environ['OAI_IMAGE_ROOT'] = str(Path(args.image_root).resolve())
    templates = {part: yaml.safe_load((ROOT/name).read_text()) for part, name in TEMPLATE_FILES.items()}
    validate_templates(templates)
    sources = [ROOT/'train.py', ROOT/'run_ca_tcl_v2.py', ROOT/'evaluate_test_cindex_new.py', ROOT/'survival_metrics.py',
               *ROOT.glob('lib/*.py'), *ROOT.glob('models/*.py'), *ROOT.glob('datasets/*.py'), *ROOT.glob('tests/*.py'),
               *(ROOT/name for name in TEMPLATE_FILES.values()),
               ROOT/'splits_patch1_clean/train.csv', ROOT/'splits_patch1_clean/val.csv']
    versions = {name: importlib.metadata.version(name) for name in
                ('torch','torchvision','numpy','pandas','scipy','scikit-survival','pycox',
                 'pytorch-warmup','PyYAML','numba','scikit-learn','matplotlib','Pillow','tqdm','torchtuples')}
    manifest = {'policy': POLICY, 'source_sha256': {str(p.relative_to(ROOT)): digest(p) for p in sources},
                'versions': versions, 'python': sys.version, 'project_root': str(ROOT), 'output_root': str(out),
                'image_root': os.environ['OAI_IMAGE_ROOT'], 'cuda_devices': torch.cuda.device_count(),
                'cuda_version': torch.version.cuda}
    with workspace_lock(out):
        backend = RealBackend(ROOT, out)
        workflow = Workflow(ROOT, out, templates, backend, manifest)
        try:
            smoke_receipt = out/'CPU_CHECKS_PASSED.json'
            if smoke_receipt.exists():
                smoke = read_json(smoke_receipt)
                if smoke['run_identity'] != workflow.run_identity or digest(out/smoke['log']) != smoke['sha256']:
                    raise RuntimeError('CPU verification receipt/log changed')
            else:
                workflow.active = 'synthetic_cpu_checks'
                log = out/'logs'/f'cpu_checks_{uuid.uuid4().hex}.log'
                backend.command([sys.executable, '-m', 'unittest', 'tests.test_ca_tcl_v2',
                                 'tests.test_training_helpers', 'tests.test_protocol_metrics',
                                 'tests.test_audit_regressions', 'tests.test_v2_checkpoint_torch', '-v'], log,
                                {'CUDA_VISIBLE_DEVICES':'', 'OMP_NUM_THREADS':'1', 'NUMBA_NUM_THREADS':'1'})
                atomic_json(smoke_receipt, {'run_identity':workflow.run_identity,
                            'log':str(log.relative_to(out)), 'sha256':digest(log)})
            workflow.run()
        except BaseException as exc:
            atomic_json(out/'failures'/f'{uuid.uuid4().hex}.json',
                        {'stage': workflow.active, 'error_type': type(exc).__name__, 'message': str(exc)})
            raise
    print('COMPLETE: seven-method validation comparison:', out/'comparison.md', flush=True)


if __name__ == '__main__':
    main()
