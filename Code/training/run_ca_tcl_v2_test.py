"""Optional, separately invoked held-out Test evaluation AFTER validation is frozen.

Never tunes on Test. Requires completed seven-method validation workflow.
Reuses best downstream weights for all 21 method/seed runs.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import uuid
from lib.v2_pipeline_state import atomic_json, digest, read_json, workspace_lock
from run_ca_tcl_v2 import (ROOT, METHODS, METHOD_LABELS, SEEDS, METRICS,
                            RealBackend, checked_metrics, require_drive_output)

def plan(out):
    complete = read_json(out/'COMPLETE.json')
    for filename, sha in complete['artifacts'].items():
        if digest(out/filename) != sha:
            raise RuntimeError(f'Validation artifact changed: {filename}')
    rows = read_json(out/'validation_runs.json')
    if {(r['method_key'],r['seed']) for r in rows} != {(m,s) for m in METHODS for s in SEEDS} or len(rows) != 21:
        raise RuntimeError('Missing or duplicate validation model/seed')
    jobs=[]
    for r in rows:
        name = r['run_key']+'_downstream'
        checkpoint=out/'checkpoints'/name/'best_model.pt'
        config=out/'configs'/f'{name}.json'
        if not checkpoint.is_file() or not config.is_file():
            raise FileNotFoundError(f'Missing frozen downstream artifact: {name}')
        jobs.append((r, checkpoint, config))
    return jobs

def run(out):
    backend=RealBackend(ROOT,out)
    jobs=plan(out)
    all_rows=[]
    for original, checkpoint, config in jobs:
        key=original['run_key']; seed=original['seed']
        base=out/'test_predictions'/key
        request={'split':'test','run_key':key,'seed':seed,
                 'checkpoint_sha256':digest(checkpoint),'config_sha256':digest(config)}
        receipt=base/'verified.json'
        if receipt.exists():
            saved=read_json(receipt)
            if saved['request']!=request:
                raise RuntimeError(f'Test artifact provenance changed: {key}')
            result=backend.verify_evaluation(base/saved['attempt'],seed,split='test')
            if result!=saved['result']:
                raise RuntimeError(f'Test result corrupted: {key}')
        else:
            base.mkdir(parents=True,exist_ok=True)
            attempt=base/f'attempt_{uuid.uuid4().hex}'
            atomic_json(attempt/'request.json',request)
            backend.evaluate(attempt,seed,checkpoint,config,split='test')
            result=backend.verify_evaluation(attempt,seed,split='test')
            atomic_json(receipt,{'request':request,'attempt':attempt.name,'result':result})
        all_rows.append({'method_key':original['method_key'],'method':original['method'],
                         'seed':seed,**checked_metrics(result['metrics'])})
    comparison=[]
    for method in METHODS:
        subset=[r for r in all_rows if r['method_key']==method]
        row={'method':METHOD_LABELS[method],'n_seeds':len(subset)}
        for metric in METRICS:
            values=[r[metric] for r in subset]
            row[metric+'_mean']=statistics.mean(values)
            row[metric+'_sd']=statistics.stdev(values)
        comparison.append(row)
    # Immutable summaries; never overwrite previous Test findings.
    from lib.v2_pipeline_state import immutable_json
    immutable_json(out/'test_runs.json',all_rows)
    immutable_json(out/'test_comparison.json',comparison)
    markdown='| Method | C-index | C-td | IBS |\n|---|---:|---:|---:|\n'
    for row in comparison:
        markdown+='| '+row['method']+' | '+' | '.join(f"{row[m+'_mean']:.4f} ± {row[m+'_sd']:.4f}" for m in METRICS)+' |\n'
    markdown+='\nExploratory held-out Test evaluation; the Test set was previously examined in this project.\n'
    path=out/'test_comparison.md'
    if path.exists() and path.read_text()!=markdown:
        raise RuntimeError('Existing Test comparison differs')
    if not path.exists():
        path.write_text(markdown)
    print('TEST COMPLETE:',path,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True)
    parser.add_argument('--drive-root',default='/content/drive')
    parser.add_argument('--image-root',default=os.environ.get('OAI_IMAGE_ROOT'))
    parser.add_argument('--plan',action='store_true')
    args=parser.parse_args()
    out=require_drive_output(args.out,args.drive_root)
    if args.plan:
        jobs=plan(out)
        print(f'Ready to evaluate {len(jobs)} frozen downstream models; NO Test inference performed.')
        return
    if not args.image_root:
        raise RuntimeError('Set OAI_IMAGE_ROOT before Test inference')
    os.environ['OAI_IMAGE_ROOT']=str(Path(args.image_root).resolve())
    # Explicit manual invocation is required; validation runner never calls this script.
    with workspace_lock(out):
        run(out)

if __name__=='__main__':
    main()
