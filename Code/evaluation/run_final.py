import os, sys, json, zipfile, tarfile, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=Path('/content/drive/MyDrive/MIDL2027_CA_TCL_V2_RUN02')
OUT=ROOT/'fairness_aware_finetuning_v1'; OUT.mkdir(exist_ok=True)
WORK=Path('/content/fair_ca_source'); WORK.mkdir(exist_ok=True)
with zipfile.ZipFile(ROOT/'MIDL2027_CA_TCL_V2_CHECKPOINT_TEST_FIXED.zip') as z:
    for n in z.namelist():
        if not n.endswith('/test.csv'): z.extract(n,WORK)
SRC=WORK/'MIDL2027_CA_TCL'; sys.path.insert(0,str(SRC))
from models.build_model import prepare_model, load_weights
from datasets.oai_2d import OAI_2D
from survival_metrics import breslow_survival
from sksurv.metrics import concordance_index_censored
D=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ATTR=['sex','race','age_group']; H=np.array([24,36,48,72]); SEEDS=[17,42,123]
METHODS=['No Pretraining','E-SSL','CA-EE','CA-EE-ORDER','CA-TCL']
co=pd.read_csv(ROOT/'fairness_audit/cohort_with_race.csv'); co['age_group']=co.age_group_code.map({0:'45–50',1:'51–64',2:'65–79'})
co['knee']=co.knee.str.upper(); co['id']=co.id.astype(int)
frames={}
for s in ['train','val']:
    p=pd.read_csv(SRC/f'splits_patch1_clean/{s}.csv'); p['knee']=p.knee.str.upper(); p['id']=p.id.astype(int)
    q=p.merge(co.loc[co.split==s,['id','knee','race','sex','age_group','event_indicator','time_to_event_m']],on=['id','knee'],validate='one_to_one',suffixes=('','_audit'))
    assert len(q)==len(p) and (q.event_indicator==q.event_indicator_audit).all() and np.allclose(q.time_to_event_m,q.time_to_event_m_audit)
    frames[s]=q
tr,va=frames['train'],frames['val']; assert not set(tr.id)&set(va.id)
assert (len(tr),len(va),int(tr.event_indicator.sum()),int(va.event_indicator.sum()))==(3531,766,334,76)

def atomic(obj,p):
    tmp=p.with_suffix('.tmp'); torch.save(obj,tmp); os.replace(tmp,p)
def csv(df,p):
    tmp=p.with_suffix('.tmp'); df.to_csv(tmp,index=False); os.replace(tmp,p)
def km(t,e):
    u=np.unique(t); g=np.cumprod([1-np.sum((t==x)&(~e))/np.sum(t>=x) for x in u]); return u,g
def G(x,left=False):
    i=np.searchsorted(ku,x,side='left' if left else 'right')-1
    return np.where(i<0,1,kg[np.maximum(i,0)])
def arrays(df): return df.time_to_event_m.to_numpy(float),df.event_indicator.to_numpy(bool)
t,e=arrays(tr); v,ve=arrays(va); ku,kg=km(t,e)
assert np.min(G(H))>0
eligible={a:[g for g,d in tr.groupby(a) if d.event_indicator.sum()>=10 and va.loc[va[a]==g,'event_indicator'].sum()>=10] for a in ATTR}
def pairs(df):
    t,e=arrays(df); i,j=np.where(e[:,None]&(t[:,None]<t[None,:])&(t[:,None]<72)); w=1/G(t[i],True)**2
    return i,j,w

def metrics(df,r,train_r):
    tt,ee=arrays(df); i,j,w=pairs(df); surv=breslow_survival(t,e,train_r,r); ix=np.searchsorted(surv.index,H,side='right')-1
    S=np.ones((len(H),len(df))); S[ix>=0]=surv.to_numpy()[ix[ix>=0]]
    rows=[]
    for a,gs in [('overall',['all'])]+list(eligible.items()):
        for g in gs:
            m=np.ones(len(df),bool) if a=='overall' else df[a].to_numpy()==g
            k=m[i]&m[j]; diff=r[i[k]]-r[j[k]]; c=np.average((diff>1e-8)+.5*(np.abs(diff)<=1e-8),weights=w[k]) if k.any() else np.nan
            bs=[]
            for h,s in zip(H,S):
                fail=ee&(tt<=h); alive=tt>h
                b=np.zeros(len(df)); b[fail]=s[fail]**2/G(tt[fail],True); b[alive]=(1-s[alive])**2/G(h)
                bs.append(b[m].mean())
            rows.append(dict(attribute=a,group=g,events=int(ee[m].sum()),Harrell_C=concordance_index_censored(ee[m],tt[m],r[m])[0],IPCW_C_72m=c,IBS_24_72m=np.trapezoid(bs,H)/48))
    return pd.DataFrame(rows),S

def score(m):
    o=m.iloc[0]; gaps=[m.loc[m.attribute==a,'IPCW_C_72m'].max()-m.loc[m.attribute==a,'IPCW_C_72m'].min() for a in ATTR]; worst=[m.loc[m.attribute==a,'IPCW_C_72m'].min() for a in ATTR]
    return float(o.IPCW_C_72m),float(o.IBS_24_72m),float(np.mean(gaps)),float(np.mean(worst))

def image_root():
    base=Path('/content/yolo_images'); candidates=[Path(os.environ['OAI_IMAGE_ROOT'])] if os.environ.get('OAI_IMAGE_ROOT') else []
    candidates += [base,base/'yolo_cropped_png',base/'yolo_cropped_png/yolo_cropped_png']
    def valid(p): return p.is_dir() and any(q.is_dir() for q in p.iterdir())
    if not any(map(valid,candidates)):
        base.mkdir(exist_ok=True)
        with tarfile.open('/content/drive/MyDrive/Mobile_App/Knee_OA/yolo_cropped_png.tar') as tf: tf.extractall(base,filter='data')
    os.environ['OAI_IMAGE_ROOT']=str(next(p for p in candidates if valid(p)))

def features(seed,run):
    ck=ROOT/'checkpoints'/f'{run}_downstream/best_model.pt'; cfg=json.loads((ROOT/'configs'/f'{run}_downstream.json').read_text()); assert ck.exists()
    cache=OUT/f'features_{seed}.pt'; sig=hashlib.sha256(ck.read_bytes()).hexdigest()
    if cache.exists():
        x=torch.load(cache,map_location='cpu',weights_only=True); assert x['sha']==sig; return x
    image_root(); model=load_weights(prepare_model(**cfg['model']),str(ck)).to(D).eval(); result={'sha':sig,'w':model.head.hazard.weight.detach().cpu().flatten(),'b':model.head.hazard.bias.detach().cpu()}
    for s in ['train','val']:
        ds=OAI_2D(str(SRC/f'splits_patch1_clean/{s}.csv'),mode='Val',image_size=cfg['data']['image_size'],seed=seed); xs=[]
        with torch.no_grad():
            for im,_,_,_,extra in DataLoader(ds,batch_size=32,shuffle=False,num_workers=2):
                h=model.head.emb(model(im.to(D),return_type='features',extra=extra).flatten(1)); xs.append(h.cpu())
        result[s]=torch.cat(xs)
    # Verify reconstructed validation scores against archived predictions.
    paths=list((ROOT/'predictions'/run).rglob(f'test_predictions_seed{seed}.csv')); assert len(paths)==1,paths
    p=pd.read_csv(paths[0]); assert np.array_equal(p.id.astype(int),va.id) and np.array_equal(p.knee.str.upper(),va.knee)
    np.testing.assert_allclose((result['val']@result['w']+result['b']).numpy(),p.log_risk,rtol=2e-4,atol=2e-4)
    atomic(result,cache); return result

# Verify frozen selection and reproduce validation artifacts before accessing test.
chosen=json.loads((OUT/'selection.json').read_text()); assert chosen['selected_lambda']==0.1 and chosen['test_used'] is False
FINAL=OUT/'final_test'; FINAL.mkdir(exist_ok=True)
sel=json.loads((ROOT/'selection.json').read_text())
def run_name(seed): return f"tune_c{sel['candidate_index']}_seed17" if seed==17 else f'main_full_seed{seed}'
def payload(seed,lam,x):
    p=torch.load(OUT/f'seed{seed}_lambda{lam:g}/best_model.pt',map_location='cpu',weights_only=True)
    assert p['original_sha']==x['sha'] and p['seed']==seed and p['lambda']==lam
    return p
def risk(x,p,h): return (h@x['w']+x['b']+((h-p['mu'])/p['sd'])@p['delta']).numpy()
for seed in SEEDS:
    x=features(seed,run_name(seed))
    for lam in [0.,.1,.5,1.]:
        p=payload(seed,lam,x); rr=risk(x,p,x['train']); vr=risk(x,p,x['val']); m,S=metrics(va,vr,rr)
        folder=OUT/f'seed{seed}_lambda{lam:g}'; saved=pd.read_csv(folder/'validation_predictions.csv'); old=pd.read_csv(folder/'metrics.csv')
        assert np.array_equal(saved.id,va.id) and np.array_equal(saved.knee,va.knee)
        np.testing.assert_allclose(vr,saved.log_risk,atol=3e-4,rtol=3e-4)
        np.testing.assert_allclose(S.T,saved[[f'S_{h}' for h in H]],atol=3e-4,rtol=3e-4)
        np.testing.assert_allclose(m[['Harrell_C','IPCW_C_72m','IBS_24_72m']],old[['Harrell_C','IPCW_C_72m','IBS_24_72m']],atol=1e-4,rtol=0)
    (OUT/f'features_{seed}.pt').unlink(missing_ok=True)
    print('Validation verified',seed,flush=True)
# Test access starts only after validation verification.
with zipfile.ZipFile(ROOT/'MIDL2027_CA_TCL_V2_CHECKPOINT_TEST_FIXED.zip') as z:
    z.extract('MIDL2027_CA_TCL/splits_patch1_clean/test.csv',WORK)
te=pd.read_csv(SRC/'splits_patch1_clean/test.csv'); te['id']=te.id.astype(int); te['knee']=te.knee.str.upper()
te=te.merge(co.loc[co.split=='test',['id','knee','sex','race','age_group','event_indicator','time_to_event_m']],on=['id','knee'],validate='one_to_one',suffixes=('','_audit'))
assert len(te)==746 and te.event_indicator.sum()==85 and not set(te.id)&(set(tr.id)|set(va.id))
assert (te.event_indicator==te.event_indicator_audit).all() and np.allclose(te.time_to_event_m,te.time_to_event_m_audit)
def archived(run,seed):
    folder=ROOT/'test_predictions'/run
    paths=list(folder.rglob(f'test_predictions_seed{seed}.csv')); assert len(paths)==1,paths
    p=pd.read_csv(paths[0]); assert np.array_equal(p.id.astype(int),te.id) and np.array_equal(p.knee.str.upper(),te.knee)
    assert np.allclose(p.time_to_event_m,te.time_to_event_m) and np.array_equal(p.event_indicator,te.event_indicator)
    s=pd.read_csv(paths[0].with_name(f'test_survival_probabilities_seed{seed}.csv'),index_col=0); assert list(s.columns)==list(map(str,range(len(te))))
    ix=np.searchsorted(s.index.astype(float),H,side='right')-1; S=np.ones((len(H),len(te))); S[ix>=0]=s.to_numpy()[ix[ix>=0]]
    return p.log_risk.to_numpy(),S
preds={}
for seed in SEEDS:
    for name,key in [('No Pretraining','no_pretraining'),('E-SSL','essl'),('CA-EE','ee_only'),('CA-EE-ORDER','ee_order'),('CA-TCL','full')]:
        preds[name,seed]=archived(run_name(seed) if key=='full' else f'main_{key}_seed{seed}',seed)
    x=features(seed,run_name(seed)); run=run_name(seed); ck=ROOT/'checkpoints'/f'{run}_downstream/best_model.pt'; cfg=json.loads((ROOT/'configs'/f'{run}_downstream.json').read_text())
    image_root(); model=load_weights(prepare_model(**cfg['model']),str(ck)).to(D).eval(); ds=OAI_2D(str(SRC/'splits_patch1_clean/test.csv'),mode='Val',image_size=cfg['data']['image_size'],seed=seed); hs=[]
    with torch.no_grad():
        for im,_,_,_,extra in DataLoader(ds,batch_size=32,shuffle=False,num_workers=2): hs.append(model.head.emb(model(im.to(D),return_type='features',extra=extra).flatten(1)).cpu())
    h=torch.cat(hs); np.testing.assert_allclose((h@x['w']+x['b']).numpy(),preds['CA-TCL',seed][0],rtol=2e-4,atol=2e-4)
    for lam,name in [(0.,'Cox fine-tuning control'),(.1,'Fair-CA-TCL')]:
        p=payload(seed,lam,x); rr=risk(x,p,x['train']); r=risk(x,p,h); _,S=metrics(te,r,rr); preds[name,seed]=(r,S)
        df=te[['id','knee','event_indicator','time_to_event_m']].copy(); df['log_risk']=r
        for hh,ss in zip(H,S): df[f'S_{hh}']=ss
        csv(df,FINAL/f'{name.replace(" ","_")}_seed{seed}.csv')
    (OUT/f'features_{seed}.pt').unlink(missing_ok=True); del model
    print('Test inference complete',seed,flush=True)
# Common estimands, participant-cluster bootstrap; fixed training censoring weights.
tt,ee=arrays(te); ids,inv=np.unique(te.id,return_inverse=True); N=len(ids); B=1000
rng=np.random.default_rng(42); counts=rng.multinomial(N,np.full(N,1/N),size=B).astype(float)
rows=[]; boots={}
for censoring in ['pooled','group_specific']:
 for a,gs in [('overall',['all'])]+[(a,sorted(te[a].dropna().unique())) for a in ATTR]:
  for g in gs:
   mask=np.ones(len(te),bool) if a=='overall' else te[a].to_numpy()==g
   trainmask=np.ones(len(tr),bool) if a=='overall' or censoring=='pooled' else tr[a].to_numpy()==g
   if not trainmask.any(): continue
   u,k=km(t[trainmask],e[trainmask]);
   def cg(x,left=False):
    ix=np.searchsorted(u,x,side='left' if left else 'right')-1; return np.where(ix<0,1,k[np.maximum(ix,0)])
   for name in sorted(set(n for n,s in preds)):
    estimates={}; samples={}
    for seed in SEEDS:
     r,S=preds[name,seed]; vals={}; bsamp={}
     for metric in ['Harrell_C','IPCW_C_72m']:
      comp=ee[:,None]&((tt[:,None]<tt[None,:])|((tt[:,None]==tt[None,:])&~ee[None,:])) if metric=='Harrell_C' else ee[:,None]&(tt[:,None]<tt[None,:])&(tt[:,None]<72)
      i,j=np.where(comp&mask[:,None]&mask[None,:]); w=np.ones(len(i)) if metric=='Harrell_C' else 1/cg(tt[i],True)**2
      if len(i) and np.isfinite(w).all():
       d=r[i]-r[j]; credit=(d>1e-8)+.5*(np.abs(d)<=1e-8); A=np.zeros((N,N)); Q=A.copy(); np.add.at(A,(inv[i],inv[j]),w); np.add.at(Q,(inv[i],inv[j]),w*credit)
       den=((counts@A)*counts).sum(1); num=((counts@Q)*counts).sum(1); vals[metric]=np.sum(w*credit)/w.sum(); bsamp[metric]=np.divide(num,den,out=np.full(B,np.nan),where=den>0)
      else: vals[metric]=np.nan; bsamp[metric]=np.full(B,np.nan)
     briers=[]; bboots=[]; denom=counts[:,inv[mask]].sum(1)
     for hh,ss in zip(H,S):
      fail=ee&(tt<=hh)&mask; alive=(tt>hh)&mask; weight=np.zeros(len(te)); ok=np.all(cg(tt[fail],True)>0) and cg(hh)>0
      if ok:
       weight[fail]=1/cg(tt[fail],True); weight[alive]=1/cg(hh); b=weight*np.where(fail,ss**2,(1-ss)**2); cal=weight*fail-(1-ss)*mask
       for metric,z in [(f'Brier_{hh}m',b),(f'CalibrationGap_{hh}m',cal)]:
        vals[metric]=z[mask].mean(); bsamp[metric]=np.divide(counts[:,inv]@z,denom,out=np.full(B,np.nan),where=denom>0)
      else:
       for metric in [f'Brier_{hh}m',f'CalibrationGap_{hh}m']: vals[metric]=np.nan; bsamp[metric]=np.full(B,np.nan)
      briers.append(vals[f'Brier_{hh}m']); bboots.append(bsamp[f'Brier_{hh}m'])
     vals['IBS_24_72m']=np.trapezoid(briers,H)/48; bsamp['IBS_24_72m']=np.trapezoid(bboots,H,axis=0)/48
     for metric,val in vals.items(): estimates.setdefault(metric,[]).append(val); samples.setdefault(metric,[]).append(bsamp[metric])
    for metric,vs in estimates.items():
     b=np.mean(samples[metric],axis=0); valid=b[np.isfinite(b)]; ci=np.percentile(valid,[2.5,97.5]) if len(valid) else [np.nan,np.nan]; point=np.mean(vs)
     rows.append(dict(method=name,attribute=a,group=g,censoring=censoring,metric=metric,mean=point,sd=np.std(vs,ddof=1),lower=ci[0],upper=ci[1],knees=int(mask.sum()),participants=len(np.unique(te.id[mask])),events=int(ee[mask].sum()),valid_bootstrap=len(valid)))
     boots[name,a,g,censoring,metric]=(point,b)
  print('Audit',censoring,a,flush=True)
summary=pd.DataFrame(rows); csv(summary,FINAL/'test_subgroup_summary.csv')
# Paired differences and gap changes for the prespecified eligible groups.
changes=[]
for key,(p,b) in boots.items():
 name,a,g,c,m=key
 if name!='Fair-CA-TCL': continue
 q,z=boots['CA-TCL',a,g,c,m]; d=b-z; v=d[np.isfinite(d)]; ci=np.percentile(v,[2.5,97.5]) if len(v) else [np.nan,np.nan]; changes.append(dict(attribute=a,group=g,censoring=c,metric=m,delta=p-q,lower=ci[0],upper=ci[1]))
csv(pd.DataFrame(changes),FINAL/'paired_changes.csv')
gaps=[]
for c in ['pooled','group_specific']:
 for a,gs in eligible.items():
  for name in sorted(set(n for n,s in preds)):
   for m in ['Harrell_C','IPCW_C_72m','IBS_24_72m']:
    pp,bb=zip(*(boots[name,a,g,c,m] for g in gs)); gap=np.max(pp)-np.min(pp); bg=np.max(bb,axis=0)-np.min(bb,axis=0); v=bg[np.isfinite(bg)]; ci=np.percentile(v,[2.5,97.5]) if len(v) else [np.nan,np.nan]; gaps.append(dict(method=name,attribute=a,censoring=c,metric=m,gap=gap,lower=ci[0],upper=ci[1]))
csv(pd.DataFrame(gaps),FINAL/'test_gaps.csv')
print(summary[(summary.attribute=='overall')&(summary.censoring=='pooled')&summary.metric.isin(['Harrell_C','IPCW_C_72m','IBS_24_72m'])].pivot(index='method',columns='metric',values='mean').to_string())
print('FINAL TEST COMPLETE',FINAL,flush=True)
