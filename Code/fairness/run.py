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

# Full-cohort pairwise surrogate, training censoring weights only.
i,j,w=pairs(tr); groups=[]
for a,gs in eligible.items():
    masks=[np.flatnonzero((tr[a].to_numpy()[i]==g)&(tr[a].to_numpy()[j]==g)) for g in gs]; groups.append(masks)
I=torch.tensor(i,device=D); J=torch.tensor(j,device=D); W=torch.tensor(w,dtype=torch.float32,device=D)
GM=[[torch.tensor(k,device=D) for k in masks] for masks in groups]
# Exact full-cohort Breslow partial likelihood, including tied event times.
ET=torch.tensor(t[e],dtype=torch.float32,device=D); T=torch.tensor(t,dtype=torch.float32,device=D); E=torch.tensor(e,device=D)
RISKSET=T[None,:]>=ET[:,None]
PROTOCOL={'version':1,'seeds':SEEDS,'lambda':[0.0,0.1,0.5,1.0],'epochs':40,'lr':0.01,'eligible':eligible,'selection':'mean validation gap; require mean IPCW C >= original - .01, IBS <= original + .005, worst-group mean >= original; otherwise flag no feasible candidate','method':'frozen CA-TCL encoder and embedding; optimize hazard residual with Cox + worst-group ranking loss; pooled IPCW; no test'}
pp=OUT/'protocol.json'
if pp.exists(): assert json.loads(pp.read_text())==PROTOCOL
else: pp.write_text(json.dumps(PROTOCOL,indent=2))

def fit(seed,x,lam):
    tag=f'seed{seed}_lambda{lam:g}'; folder=OUT/tag; folder.mkdir(exist_ok=True); done=folder/'metrics.csv'; best=folder/'best_model.pt'; resume=folder/'resume.pt'
    if done.exists(): assert best.exists(); resume.unlink(missing_ok=True); return pd.read_csv(done)
    # Standardized hidden features; zero residual starts exactly at original risk.
    X=x['train'].to(D); V=x['val'].to(D); mu=X.mean(0); sd=X.std(0).clamp_min(1e-4); Xn=(X-mu)/sd; Vn=(V-mu)/sd
    w0=x['w'].to(D); b=x['b'].to(D); r0=X@w0+b; v0=V@w0+b
    delta=torch.nn.Parameter(torch.zeros(X.shape[1],device=D)); opt=torch.optim.Adam([delta],lr=.01)
    base,_=metrics(va,v0.cpu().numpy(),r0.cpu().numpy()); bc,bi,bg,bw=score(base)
    start=0; bestkey=None
    if resume.exists():
        st=torch.load(resume,map_location=D,weights_only=True); delta.data.copy_(st['delta']); opt.load_state_dict(st['optimizer']); start=st['epoch']+1; bestkey=st['bestkey']; atomic(st['best'],best)
    for ep in range(start,41):
        if ep:
            opt.zero_grad(); r=r0+Xn@delta; cox=(torch.logsumexp(r[None,:].masked_fill(~RISKSET,-torch.inf),dim=1)-r[E]).mean()
            pl=F.softplus(-(r[I]-r[J])); worst=[]
            for masks in GM:
                ls=torch.stack([(pl[k]*W[k]).sum()/W[k].sum() for k in masks]); worst.append(ls.max())
            loss=cox+lam*torch.stack(worst).mean()+.01*delta.square().mean(); assert torch.isfinite(loss); loss.backward(); opt.step()
        with torch.no_grad():
            rr=(r0+Xn@delta).cpu().numpy(); vr=(v0+Vn@delta).cpu().numpy(); m,S=metrics(va,vr,rr); c,ib,g,worst=score(m)
        feasible=c>=bc-.01 and ib<=bi+.005 and worst>=bw-1e-8
        key=(int(feasible),-g,c) if lam else (1,c,-ib)
        if bestkey is None or key>tuple(bestkey):
            bestkey=key; payload={'delta':delta.detach().cpu(),'mu':mu.cpu(),'sd':sd.cpu(),'original_sha':x['sha'],'seed':seed,'lambda':lam,'epoch':ep}; atomic(payload,best)
        payload=torch.load(best,map_location='cpu',weights_only=True)
        atomic({'delta':delta.detach().cpu(),'optimizer':opt.state_dict(),'epoch':ep,'bestkey':list(bestkey),'best':payload},resume)
        if ep%10==0: print(tag,ep,c,ib,g,flush=True)
    p=torch.load(best,map_location='cpu',weights_only=True); d=p['delta'].to(D)
    rr=(r0+Xn@d).cpu().numpy(); vr=(v0+Vn@d).cpu().numpy(); m,S=metrics(va,vr,rr); m['seed']=seed; m['lambda']=lam; m['epoch']=p['epoch']; m['method']='Fair-CA-TCL' if lam else 'Cox fine-tuning control'
    pred=va[['id','knee','event_indicator','time_to_event_m']].copy(); pred['log_risk']=vr
    for h,s in zip(H,S): pred[f'S_{h}']=s
    csv(pred,folder/'validation_predictions.csv'); csv(m,done); resume.unlink(missing_ok=True); return m

allrows=[]; originals=[]; sel=json.loads((ROOT/'selection.json').read_text())
for seed in SEEDS:
    run=f"tune_c{sel['candidate_index']}_seed17" if seed==17 else f'main_full_seed{seed}'
    x=features(seed,run); m,_=metrics(va,(x['val']@x['w']+x['b']).numpy(),(x['train']@x['w']+x['b']).numpy()); m['seed']=seed; originals.append(m)
    for lam in PROTOCOL['lambda']: allrows.append(fit(seed,x,lam))
    # Features are small but disposable after all jobs for this seed.
    (OUT/f'features_{seed}.pt').unlink(missing_ok=True)
base=pd.concat(originals); results=pd.concat(allrows); csv(base,OUT/'original_ca_tcl_recomputed.csv'); csv(results,OUT/'validation_all.csv')
bs=np.mean([score(m) for _,m in base.groupby('seed')],axis=0); rows=[]
for lam,d in results.groupby('lambda'):
    c,ib,g,worst=np.mean([score(m) for _,m in d.groupby('seed')],axis=0); rows.append(dict(lambda_f=lam,IPCW_C=c,IBS=ib,mean_gap=g,mean_worst=worst,feasible=bool(c>=bs[0]-.01 and ib<=bs[1]+.005 and worst>=bs[3] and g<bs[2])))
sumdf=pd.DataFrame(rows); csv(sumdf,OUT/'validation_selection.csv'); ok=sumdf[(sumdf.lambda_f>0)&sumdf.feasible].sort_values('mean_gap'); chosen=None if ok.empty else float(ok.iloc[0].lambda_f)
(OUT/'selection.json').write_text(json.dumps({'selected_lambda':chosen,'test_used':False,'status':'no feasible improvement' if chosen is None else 'selected on validation'},indent=2))
old=pd.read_csv(ROOT/'fairness_audit/step3/step3b_three_seed_summary.csv'); old=old[old.method.isin(METHODS)&(old.censoring=='pooled')]; csv(old,OUT/'five_baselines_audit.csv')
print(sumdf.to_string(index=False)); print('Selected:',chosen,'Results:',OUT,flush=True)
comparison=old[(old.attribute=='overall') & old.metric.isin(['Harrell_C','IPCW_C_72m','IBS_24_72m'])].pivot_table(index='method',columns='metric',values='mean').reset_index()
if chosen is not None:
    selected=results[(results['lambda']==chosen)&(results.attribute=='overall')]
    comparison=pd.concat([comparison,pd.DataFrame([{'method':'Fair-CA-TCL downstream',**selected[['Harrell_C','IPCW_C_72m','IBS_24_72m']].mean().to_dict()}])],ignore_index=True)
csv(comparison,OUT/'comparison.csv')
print(comparison.to_string(index=False))
