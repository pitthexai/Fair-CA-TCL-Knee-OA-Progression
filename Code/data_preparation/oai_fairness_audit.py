
import argparse, zipfile, pathlib, re, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASELINES={'main_no_pretraining':'No Pretraining','main_essl':'E-SSL','main_ee_only':'CA-EE','main_ee_order':'CA-EE-ORDER','main_full':'CA-TCL'}

def first(root,glob):
    matches=sorted(root.glob(glob))
    if not matches: raise FileNotFoundError(f'Missing {glob} in {root}')
    return matches[0]

def splits(root):
    candidates=sorted(root.glob('*V2*FIXED*.zip')) or sorted(root.glob('MIDL2027_CA_TCL*.zip'))
    for path in candidates:
        with zipfile.ZipFile(path) as z:
            names=z.namelist()
            found={s:next((n for n in names if n.endswith(f'splits_patch1_clean/{s}.csv')),None) for s in ['train','val','test']}
            if all(found.values()):
                frames=[]
                for s,n in found.items():
                    df=pd.read_csv(z.open(n));df['split']=s;frames.append(df)
                return pd.concat(frames,ignore_index=True),str(path)
    raise FileNotFoundError('No ZIP contains all three splits_patch1_clean CSVs')

def norm_id(s):return pd.to_numeric(s,errors='coerce').astype('Int64')
def category(series):return series.astype('string').str.replace(r'^\s*\d+\s*:\s*','',regex=True).str.strip().fillna('Missing')
def clean_race(s):
    x=category(s)
    return x.replace({'nan':'Missing','':'Missing','.D: Don t Know/Unknown/Uncertain':'Unknown / Refused','.R: Refused':'Unknown / Refused'})
def age_group(age):
    return pd.cut(pd.to_numeric(age,errors='coerce'),bins=[-np.inf,59,69,np.inf],labels=['<60','60–69','70+']).astype('string').fillna('Missing')
def report_group(df,col):
    rows=[]
    for name,g in df.groupby(col,dropna=False,observed=True):
        t=pd.to_numeric(g.time_to_event_m,errors='coerce')
        e=pd.to_numeric(g.event_indicator,errors='coerce')
        rows.append(dict(group_variable=col,group=str(name),participants=g.id.nunique(),knees=len(g),events=int((e==1).sum()),censored=int((e==0).sum()),event_fraction=float((e==1).mean()),followup_median_months=float(t.median()),followup_iqr_q25=float(t.quantile(.25)),followup_iqr_q75=float(t.quantile(.75)),age_mean=float(g.age.mean()),bmi_mean=float(g.bmi.mean()),kl_mean=float(g.baseline_kl.mean()),missing_time=int(t.isna().sum())))
    return rows

def prediction_files(root):
    for path in sorted(root.glob('*predictions*.zip')):
        split='test' if path.name.startswith('test_predictions') else 'val'
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not re.search(r'/test_predictions_seed\d+\.csv$',name):continue
                m=re.search(r'/(main_[^/]+)_seed(\d+)/',name)
                if not m or m.group(1) not in BASELINES:continue
                yield path,z.read(name),split,m.group(1),int(m.group(2)),name

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);args=ap.parse_args()
    root=args.root;out=args.out;out.mkdir(parents=True,exist_ok=True)
    cohort,source=splits(root)
    cohort['id']=norm_id(cohort.id)
    demographics=pd.read_excel(first(root,'MeasInventory*.xlsx'),usecols=['id','P02RACE','P02HISP','P02SEX','V00AGE'])
    demographics['id']=norm_id(demographics.id)
    if demographics.id.duplicated().any():raise ValueError('Duplicate participant IDs in demographics: merge unsafe')
    demographics['race']=clean_race(demographics.P02RACE)
    demographics['ethnicity']=category(demographics.P02HISP)
    cohort=cohort.merge(demographics[['id','race','ethnicity']],on='id',how='left',validate='many_to_one',indicator=True)
    cohort['race']=cohort.race.fillna('Missing');cohort['ethnicity']=cohort.ethnicity.fillna('Missing')
    cohort['sex']=np.where(pd.to_numeric(cohort.sex_male,errors='coerce')==1,'Male',np.where(pd.to_numeric(cohort.sex_male,errors='coerce')==0,'Female','Missing'))
    cohort['age_group']=age_group(cohort.age)
    cohort.to_csv(out/'cohort_with_race.csv',index=False)
    group_cols=['race','sex','age_group','ethnicity']
    rows=[]
    for split,g in [('all',cohort)]+list(cohort.groupby('split')):
        for col in group_cols:
            for row in report_group(g,col):row['split']=split;rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'demographics_events_censoring.csv',index=False)
    kl=cohort.groupby(['split','race','baseline_kl'],dropna=False).agg(knees=('id','size'),participants=('id','nunique'),events=('event_indicator','sum')).reset_index()
    kl.to_csv(out/'race_by_KL.csv',index=False)
    split_ids={s:set(g.id.dropna()) for s,g in cohort.groupby('split')}
    leakage={f'{a}_vs_{b}':len(split_ids[a]&split_ids[b]) for a,b in [('train','val'),('train','test'),('val','test')]}
    audit={'cohort_source':source,'knees':len(cohort),'participants':int(cohort.id.nunique()),'events':int(cohort.event_indicator.sum()),'race_missing_knees':int((cohort.race=='Missing').sum()),'race_missing_participants':int(cohort.loc[cohort.race=='Missing','id'].nunique()),'demographic_join_unmatched_knees':int((cohort._merge=='left_only').sum()),'split_leakage_participants':leakage}
    if any(leakage.values()):raise ValueError('Participant overlap across splits')
    for col in ['race','sex','age_group']:
        subset=summary[(summary.split=='all')&(summary.group_variable==col)].sort_values('knees',ascending=False)
        fig,ax=plt.subplots(figsize=(max(7,len(subset)*1.1),4))
        ax.bar(subset.group,subset.events,label='Observed events');ax.bar(subset.group,subset.censored,bottom=subset.events,label='Right-censored')
        ax.set_title(f'Observed event and censoring counts by {col}');ax.set_ylabel('Knees');ax.legend();ax.tick_params(axis='x',rotation=25);fig.tight_layout();fig.savefig(out/f'{col}_events_censoring.png',dpi=140);plt.close(fig)
    # Exploratory Harrell C-index by subgroup: report only where estimable.
    predrows=[];inventory=[];seen=set()
    try:
        from sksurv.metrics import concordance_index_censored
        has_sksurv=True
    except ImportError:
        has_sksurv=False
        warnings.warn('scikit-survival missing: subgroup C-index not calculated; demographic outputs still available')
    for path,blob,split,method,seed,name in prediction_files(root):
        key=(split,method,seed)
        if key in seen:continue
        seen.add(key)
        from io import BytesIO
        p=pd.read_csv(BytesIO(blob))
        if not {'id','knee','time_to_event_m','event_indicator','log_risk'}.issubset(p.columns):continue
        p['id']=norm_id(p.id)
        # Verify the exact original knee/time/event records before merging.
        original=cohort.loc[cohort.split==split,['id','knee','time_to_event_m','event_indicator','race','sex','age_group']]
        if p.duplicated(['id','knee']).any():raise ValueError(f'Duplicate predictions: {name}')
        q=p.merge(original,on=['id','knee'],how='left',validate='one_to_one',suffixes=('_pred','_original'),indicator=True)
        matched=(q._merge=='both')
        if not matched.all():raise ValueError(f'Prediction IDs mismatch: {name} ({(~matched).sum()})')
        if not np.allclose(q.time_to_event_m_pred,q.time_to_event_m_original,equal_nan=True) or not np.array_equal(q.event_indicator_pred.to_numpy(),q.event_indicator_original.to_numpy()):raise ValueError(f'Prediction outcomes mismatch: {name}')
        inventory.append(dict(split=split,method=BASELINES[method],seed=seed,n=len(q),events=int(q.event_indicator_pred.sum()),file=name))
        for col in ['race','sex','age_group']:
            for group,g in q.groupby(col,dropna=False):
                ev=g.event_indicator_pred.astype(bool).to_numpy();times=g.time_to_event_m_pred.to_numpy(float);risk=g.log_risk.to_numpy(float)
                result=np.nan
                if has_sksurv and len(g)>=2 and ev.sum()>=2 and (~ev).sum()>=1:
                    try:result=float(concordance_index_censored(ev,times,risk)[0])
                    except (ValueError,ZeroDivisionError):pass
                predrows.append(dict(split=split,method=BASELINES[method],seed=seed,group_variable=col,group=str(group),knees=len(g),participants=g.id.nunique(),events=int(ev.sum()),harrell_cindex=result))
    pd.DataFrame(inventory,columns=['split','method','seed','n','events','file']).to_csv(out/'prediction_inventory.csv',index=False)
    pd.DataFrame(predrows,columns=['split','method','seed','group_variable','group','knees','participants','events','harrell_cindex']).to_csv(out/'exploratory_subgroup_cindex.csv',index=False)
    audit['prediction_files_checked']=len(inventory);audit['sksurv_available']=has_sksurv
    audit['missing_prediction_combinations']=[dict(split=sp,method=BASELINES[m],seed=sd) for sp in ['val','test'] for m in BASELINES for sd in [17,42,123] if (sp,m,sd) not in seen]
    (out/'audit_checks.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    print('SUCCESS — CPU-only descriptive audit completed')
    print(json.dumps(audit,indent=2,ensure_ascii=False))
    print('\nMain demographic table:\n',summary[(summary.split=='all')&(summary.group_variable=='race')][['group','participants','knees','events','censored','followup_median_months']].to_string(index=False))
    print('\nOutputs:',out.resolve())
    print('NOTE: subgroup C-index is exploratory. IBS, censoring-adjusted concordance, calibration and participant-cluster bootstrap require a separate validated survival-analysis stage.')
if __name__=='__main__':main()
