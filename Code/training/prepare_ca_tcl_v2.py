"""Write isolated v2 ablation configs; NEVER launches training or evaluation."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, help='New, nonexistent directory')
    parser.add_argument('--seed', type=int, choices=(17, 42, 123), default=17)
    parser.add_argument('--alpha', type=float, default=1.)
    parser.add_argument('--beta', type=float, default=1.)
    parser.add_argument('--temporal-tau', type=float, default=24.)
    parser.add_argument('--survival-weight', type=float, default=1.)
    parser.add_argument('--uniform-batches', action='store_true', help='Sampler ablation')
    parser.add_argument('--keep-near-event-negatives', action='store_true', help='Mask ablation')
    args = parser.parse_args()
    import math
    if not all(math.isfinite(x) for x in (args.alpha, args.beta, args.temporal_tau, args.survival_weight)) or min(args.alpha, args.beta, args.survival_weight) < 0 or args.temporal_tau <= 0:
        parser.error('Require nonnegative finite weights and positive temporal tau')
    root = Path(__file__).resolve().parent
    out = Path(args.out).resolve()
    # Exclusive creation protects existing configs, predictions and checkpoints.
    out.mkdir(parents=True, exist_ok=False)
    pre = yaml.safe_load((root/'config_oai_tessl_pretrain.yaml').read_text())
    downstream = yaml.safe_load((root/'config_oai_tessl.yaml').read_text())
    for variant in ('ee_only', 'ee_order', 'full'):
        stage = f'ca_tcl_v2_{variant}_pretrain_seed{args.seed}'
        for part, base in [('pretrain', pre), ('downstream', downstream)]:
            cfg = copy.deepcopy(base)
            cfg['seed'] = args.seed
            cfg['model'].setdefault('use_clinical', True)
            # create_exp_folder prefixes figures/; use a relative unique output folder.
            cfg['output_folder'] = f'ca_tcl_v2/{out.name}/{variant}_{part}_seed{args.seed}'
            for split in ('train', 'val', 'test'):
                cfg['data'][split+'_csv'] = str(root/'splits_patch1_clean'/f'{split}.csv')
            if part == 'pretrain':
                cfg['training_parameters'].update(
                    contrastive_type='CATCL_V2', ca_variant=variant, pretrain=None,
                    alpha=args.alpha, beta=args.beta, temporal_tau=args.temporal_tau,
                    survival_weight=args.survival_weight, temperature=.07,
                    baseline_boundaries=[12.,24.,36.,48.,60.,72.,84.,96.],
                    event_stratified_batches=not args.uniform_batches,
                    mask_near_events=not args.keep_near_event_negatives)
            else:
                cfg['training_parameters']['pretrain'] = str(out/'checkpoints'/stage/'best_model.pt')
            with (out/f'{variant}_{part}_seed{args.seed}.yaml').open('x') as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
    sources = [*root.glob('*.py'), *root.glob('*.yaml'), *root.glob('lib/*.py'),
               *root.glob('models/*.py'), *root.glob('datasets/*.py'), *root.glob('splits_patch1_clean/*.csv')]
    with (out/'manifest.json').open('x') as f:
        json.dump({'method': 'CA-TCL-v2', 'args': vars(args),
                   'sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}, f, indent=2)
    print('Created configs only:', out)
    print('No training or inference was run. Do not reuse v1 alpha/beta selections.')


if __name__ == '__main__':
    main()
