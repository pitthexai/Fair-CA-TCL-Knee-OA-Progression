"""Independent MIDL run. No previous paper checkpoints/results imported."""
import argparse,os,sys,subprocess,shutil,json,time,hashlib,tarfile
from pathlib import Path
import numpy as np,pandas as pd,torch,yaml
from survival_metrics import evaluate_survival,fit_validation_calibrator,apply_hazard_scale
from analysis_reports import calibration_report, bootstrap_and_sensitivity
ROOT=Path(__file__).resolve().parent
SPLITS=ROOT/'splits_patch1_clean'
SEEDS=[17,42,123]
CA_TUNING_GRID=[(1.1,0.5),(1.1,0.7),(1.5,0.5),(1.5,0.7)]
CA_SELECTION_FILE=Path(os.environ.get('MIDL_RESULTS',str(ROOT/'results_midl_audit_v3')))/'ca_alpha_beta_selection.json'
METHODS=['No-pretraining','SSL','E-SSL','TE-SSL','CA-EE','CA-EE-ORDER','CA-TCL']
BASE={'No-pretraining':'config_oai_nopretrain.yaml','SSL':'config_oai_ssl.yaml','E-SSL':'config_oai_essl.yaml','TE-SSL':'config_oai_tessl.yaml'}
PRE={'SSL':'config_oai_ssl_pretrain.yaml','E-SSL':'config_oai_essl_pretrain.yaml','TE-SSL':'config_oai_tessl_pretrain.yaml'}
VAR={'CA-EE':'ee_only','CA-EE-ORDER':'ee_order','CA-TCL':'full'}
RESULTS=Path(os.environ.get('MIDL_RESULTS',str(ROOT/'results_midl_audit_v3')))
CKPT=RESULTS/'checkpoints'


def cmd(args,log,env=None):
    log.parent.mkdir(parents=True,exist_ok=True)
    print('RUN:', ' '.join(map(str,args)),flush=True)
    e=os.environ.copy();e.update(env or {});e['PYTHONPATH']=str(ROOT)+os.pathsep+e.get('PYTHONPATH','')
    with open(log,'a') as f:
        p=subprocess.Popen([str(x) for x in args],cwd=ROOT,env=e,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        for line in p.stdout:print(line,end='',flush=True);f.write(line);f.flush()
        code=p.wait()
    if code:raise RuntimeError(f'Stage failed ({code}); see {log}')


def config(method,seed,stage,pretrained=None,alpha_beta=None,tag=None):
    is_pre=stage=='pretrain'; base=PRE.get(method,'config_oai_tessl_pretrain.yaml') if is_pre else BASE.get(method,'config_oai_tessl.yaml')
    cfg=yaml.safe_load((ROOT/base).read_text())
    cfg['model'].setdefault('use_clinical', True)  # record the historical default explicitly
    cfg['seed']=seed;cfg['output_folder']=f'midl2027/{method.lower().replace("-","_")}_{stage}_seed{seed}'+(f'_{tag}' if tag else '')
    for k in ['train','val','test']:cfg['data'][k+'_csv']=str(SPLITS/(k+'.csv'))
    cfg['training_parameters'].update(epochs=120,early_stopping_patience=15,early_stopping_min_delta=1e-4)
    if is_pre:
        cfg['training_parameters']['paradigm']='Contrastive'
        if method in VAR:
            cfg['training_parameters'].update(contrastive_type='CATCL',ca_variant=VAR[method],alpha=(alpha_beta or (1.1,0.7))[0],beta=(alpha_beta or (1.1,0.7))[1],ranking_weight=0.1,censored_weight=0.1)
    else:
        cfg['training_parameters']['pretrain']=str(pretrained) if pretrained else None
    dest=RESULTS/'configs'/(f'{method}_{stage}_{seed}'+(f'_{tag}' if tag else '')+'.yaml');dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(yaml.safe_dump(cfg,sort_keys=False));return dest


def stage(method,seed,part,pretrained=None,alpha_beta=None,tag=None):
    name=(f'midl_{method}_{part}_{seed}'+(f'_{tag}' if tag else '')).replace(' ','_').replace('-','_').lower()
    d=CKPT/name;d.mkdir(parents=True,exist_ok=True)
    c=config(method,seed,part,pretrained,alpha_beta=alpha_beta,tag=tag)
    if not ((d/'COMPLETED').exists() and (d/'best_model.pt').exists()):
        cmd([sys.executable,'-u','train.py','--config',c],RESULTS/'logs'/f'{name}.log',{'JAMIA_CHECKPOINT_DIR':str(CKPT),'JAMIA_STAGE_NAME':name})
    if not (d/'best_model.pt').exists():raise RuntimeError(f'Missing best checkpoint: {name}')
    return d/'best_model.pt',c


def evaluate(method,seed,c,ckpt,split):
    out=RESULTS/'predictions'/method/str(seed)/split
    pred=out/f'test_predictions_seed{seed}.csv';surv=out/f'test_survival_probabilities_seed{seed}.csv'
    if not pred.exists() or not surv.exists():
        out.mkdir(parents=True,exist_ok=True)
        exp=out/'model';exp.mkdir(exist_ok=True)
        shutil.copy2(ckpt,exp/'best_model.pt')
        cmd([sys.executable,'-u','evaluate_test_cindex_new.py','--exp',exp,'--config',c,'--seed',seed,'--test_csv',SPLITS/(split+'.csv'),'--train_csv',SPLITS/'train.csv','--out_dir',out],RESULTS/'logs'/f'eval_{method}_{seed}_{split}.log')
        (exp/'best_model.pt').unlink(missing_ok=True)
    return pred,surv


def read_metrics(pred,surv):
    train=pd.read_csv(SPLITS/'train.csv');p=pd.read_csv(pred);s=pd.read_csv(surv,index_col=0);s.index=s.index.astype(float)
    metrics=evaluate_survival(train.time_to_event_m,train.event_indicator,p.time_to_event_m,p.event_indicator,p.log_risk,s)
    return metrics,p,s


def calibrate(method,seed,validation,test):
    train=pd.read_csv(SPLITS/'train.csv'); vm,vp,vs=validation;tm,tp,ts=test
    cal=fit_validation_calibrator(train.time_to_event_m,train.event_indicator,vp.time_to_event_m,vp.event_indicator,vp.log_risk,vs)
    calibrated=apply_hazard_scale(ts,cal['gamma'])
    calibrated.to_csv(RESULTS/'predictions'/method/str(seed)/'test'/'calibrated_survival.csv')
    cm=evaluate_survival(train.time_to_event_m,train.event_indicator,tp.time_to_event_m,tp.event_indicator,tp.log_risk,calibrated)
    (RESULTS/'predictions'/method/str(seed)/'calibration.json').write_text(json.dumps(cal,indent=2))
    return cm,cal


def validate_inputs():
    frames={k:pd.read_csv(SPLITS/(k+'.csv')) for k in ['train','val','test']}
    needed={'id','knee','crop_path_win','event_indicator','time_to_event_m','baseline_kl','age','sex_male','bmi'}
    for k,f in frames.items():
        assert needed.issubset(f.columns),(k,needed-set(f.columns))
        assert not f[list(needed)].isna().any().any(),f'NaN in {k}'
    assert [len(frames[k]) for k in ['train','val','test']]==[3531,766,746]
    assert sum(int(f.event_indicator.sum()) for f in frames.values())==495
    assert not (set(frames['train'].id)&set(frames['val'].id))
    assert not (set(frames['train'].id)&set(frames['test'].id))
    assert not (set(frames['val'].id)&set(frames['test'].id))
    root=Path(os.environ.get('OAI_IMAGE_ROOT',''))
    if not root.is_dir():raise FileNotFoundError('Set OAI_IMAGE_ROOT to extracted image root')
    for k,f in frames.items():
        missing=[]
        for raw in f.crop_path_win:
            rel=str(raw).replace('\\','/').split('/yolo_cropped_png/',1)[-1]
            if not (root/rel).is_file():missing.append(rel)
        if missing:raise FileNotFoundError(f'{k}: {len(missing)} missing images, first {missing[:2]}')
    print('PREFLIGHT PASS: all 5043 images and participant-separated splits verified',flush=True)


def bootstrap_summary():
    # Participant-level paired bootstrap, resampling each participant as a cluster.
    from sksurv.metrics import concordance_index_censored
    rows=[];rng=np.random.default_rng(2027)
    for seed in SEEDS:
        paths={m:RESULTS/'predictions'/m/str(seed)/'test'/f'test_predictions_seed{seed}.csv' for m in METHODS}
        if not all(p.exists() for p in paths.values()):continue
        data={m:pd.read_csv(p) for m,p in paths.items()}
        ids=pd.read_csv(SPLITS/'test.csv')['id'].to_numpy();unique=np.unique(ids)
        # Predictions are assumed to be in test CSV order; verify outcomes before bootstrapping.
        original=pd.read_csv(SPLITS/'test.csv')
        for m,p in data.items():
            if len(p)!=len(original) or not np.allclose(p.time_to_event_m,original.time_to_event_m) or not np.array_equal(p.event_indicator.to_numpy(),original.event_indicator.to_numpy()):
                raise ValueError(f'Prediction order mismatch for {m} seed {seed}')
        risks={m:data[m].log_risk.to_numpy() for m in METHODS}
        t=original.time_to_event_m.to_numpy();e=original.event_indicator.to_numpy().astype(bool)
        indexes={u:np.flatnonzero(ids==u) for u in unique}
        for b in range(1000):
            sample=rng.choice(unique,size=len(unique),replace=True)
            ix=np.concatenate([indexes[u] for u in sample])
            if e[ix].sum()<2:continue
            values={}
            for m in METHODS:
                try:values[m]=float(concordance_index_censored(e[ix],t[ix],risks[m][ix])[0])
                except ValueError:values[m]=np.nan
            for m,v in values.items():rows.append({'seed':seed,'bootstrap':b,'method':m,'cindex':v,'delta_vs_ca_tcl':values['CA-TCL']-v})
    if rows:
        pd.DataFrame(rows).to_csv(RESULTS/'bootstrap_participant_cindex.csv',index=False)



def tune_ca_alpha_beta(seed=17):
    """Four predeclared CA-TCL candidates; validation C-td selects winner; test untouched."""
    if CA_SELECTION_FILE.exists():
        print('Existing selection:',CA_SELECTION_FILE,'(remove only if intentionally re-running tuning)')
        return
    rows=[]
    for alpha,beta in CA_TUNING_GRID:
        tag=f'tune_a{alpha:g}_b{beta:g}'.replace('.','p')
        print(f'\n=== CA-TCL tuning alpha={alpha}, beta={beta}, seed={seed} ===',flush=True)
        pre,_=stage('CA-TCL',seed,'pretrain',alpha_beta=(alpha,beta),tag=tag)
        ck,c=stage('CA-TCL',seed,'downstream',pretrained=pre,alpha_beta=(alpha,beta),tag=tag)
        # Evaluate validation only. Store in candidate-specific directory to avoid collision.
        out=RESULTS/'tuning'/tag/'validation';out.mkdir(parents=True,exist_ok=True)
        exp=out/'model';exp.mkdir(exist_ok=True)
        pred=out/f'test_predictions_seed{seed}.csv'
        surv=out/f'test_survival_probabilities_seed{seed}.csv'
        if not (pred.exists() and surv.exists()):
            shutil.copy2(ck,exp/'best_model.pt')
            try:
                cmd([sys.executable,'-u','evaluate_test_cindex_new.py','--exp',exp,'--config',c,'--seed',seed,'--test_csv',SPLITS/'val.csv','--train_csv',SPLITS/'train.csv','--out_dir',out],RESULTS/'logs'/f'tuning_{tag}.log')
            finally:
                (exp/'best_model.pt').unlink(missing_ok=True)
        metrics,_,_=read_metrics(pred,surv)
        score=float(metrics['ctd'])
        if not np.isfinite(score):raise RuntimeError(f'Nonfinite validation C-td for {tag}: {metrics}')
        rows.append({'alpha':alpha,'beta':beta,'seed':seed,'validation_ctd':score,'validation_cindex':float(metrics['cindex']),'validation_ibs':float(metrics['ibs'])})
        pd.DataFrame(rows).to_csv(RESULTS/'ca_alpha_beta_tuning_results.csv',index=False)
    winner=max(rows,key=lambda r:r['validation_ctd'])
    payload={'selection_metric':'validation_ctd','selection_rule':'highest C-td; ties resolved by predeclared grid order','tuning_seed':seed,'grid':CA_TUNING_GRID,'candidates':rows,'selected_alpha':winner['alpha'],'selected_beta':winner['beta'],'test_used_for_selection':False}
    CA_SELECTION_FILE.parent.mkdir(parents=True,exist_ok=True)
    CA_SELECTION_FILE.write_text(json.dumps(payload,indent=2))
    print('CA-TCL alpha/beta selected using validation only:',winner,flush=True)

def selected_ca_alpha_beta():
    if not CA_SELECTION_FILE.exists():
        raise RuntimeError('Run --tune-ca first to select CA alpha/beta on validation before main runs.')
    x=json.loads(CA_SELECTION_FILE.read_text())
    return float(x['selected_alpha']),float(x['selected_beta'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tune-ca',action='store_true',help='Four-combination CA alpha/beta validation search using seed 17; no test access');parser.add_argument('--preflight-only',action='store_true');parser.add_argument('--seed',type=int,choices=SEEDS);parser.add_argument('--final-test',action='store_true',help='Evaluate locked checkpoints on test only after all decisions are frozen');args=parser.parse_args()
    # A completed old stage must never silently count as a corrected run.
    sources = sorted([*ROOT.glob('*.py'), *ROOT.glob('*.yaml'), *ROOT.glob('lib/*.py'), *ROOT.glob('models/*.py'), *ROOT.glob('datasets/*.py'), *SPLITS.glob('*.csv')])
    manifest = {'protocol': 'MIDL_AUDIT_V3', 'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    marker = RESULTS/'source_manifest.json'
    if marker.exists():
        if json.loads(marker.read_text()) != manifest:
            raise RuntimeError('Source/split manifest changed; choose a fresh MIDL_RESULTS directory')
    elif RESULTS.exists() and any(RESULTS.iterdir()):
        raise RuntimeError('Existing unversioned results are protected; choose a fresh MIDL_RESULTS directory')
    RESULTS.mkdir(parents=True,exist_ok=True)
    if not marker.exists(): marker.write_text(json.dumps(manifest, indent=2))
    validate_inputs()
    if args.preflight_only:return
    if args.tune_ca:
        if args.final_test:raise ValueError('--tune-ca and --final-test cannot be combined')
        tune_ca_alpha_beta(seed=17)
        return
    ca_ab=selected_ca_alpha_beta()
    if args.final_test and not (RESULTS/"VALIDATION_LOCKED").exists():
        raise RuntimeError("Final test is locked. Complete validation, document frozen decisions, then create VALIDATION_LOCKED in results folder.")
    summary=RESULTS/'metrics_all.csv'
    for seed in ([args.seed] if args.seed else SEEDS):
        for method in METHODS:
            print(f'\n===== MIDL {method} SEED {seed} =====',flush=True)
            pre=None
            if method!='No-pretraining':pre,_=stage(method,seed,'pretrain',alpha_beta=ca_ab if method in VAR else None)
            ck,c=stage(method,seed,'downstream',pre,alpha_beta=ca_ab if method in VAR else None)
            v=read_metrics(*evaluate(method,seed,c,ck,'val'))
            row={'method':method,'seed':seed,**{'validation_'+k:value for k,value in v[0].items()}}
            if args.final_test:
                t=read_metrics(*evaluate(method,seed,c,ck,'test'))
                calibrated,cal=calibrate(method,seed,v,t)
                row.update({**{'test_'+k:value for k,value in t[0].items()},'calibration_gamma':cal['gamma'],'calibrated_ibs':calibrated['ibs']})
            existing=pd.read_csv(summary) if summary.exists() else pd.DataFrame()
            existing=existing[~((existing.method==method)&(existing.seed==seed))] if len(existing) else existing
            pd.concat([existing,pd.DataFrame([row])],ignore_index=True).to_csv(summary,index=False)
            print('SAVED',row,flush=True)
    if args.final_test:
        for seed in ([args.seed] if args.seed else SEEDS):
            for method in METHODS:
                base=RESULTS/'predictions'/method/str(seed)/'test'
                pred=base/f'test_predictions_seed{seed}.csv'
                surv=base/'calibrated_survival.csv'
                if pred.exists() and surv.exists():
                    calibration_report(pd.read_csv(pred),pd.read_csv(surv,index_col=0),base/'calibration')
            paths={m:RESULTS/'predictions'/m/str(seed)/'test'/f'test_predictions_seed{seed}.csv' for m in METHODS}
            if all(p.exists() for p in paths.values()):
                bootstrap_and_sensitivity(SPLITS/'test.csv',paths,RESULTS/'statistical_reports'/f'seed_{seed}')

    print('COMPLETE: see',RESULTS,flush=True)
if __name__=='__main__':main()
