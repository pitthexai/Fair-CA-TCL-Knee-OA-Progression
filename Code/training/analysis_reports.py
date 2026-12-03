"""Final-test-only descriptive reporting. No training or hyperparameter selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from sksurv.nonparametric import kaplan_meier_estimator
from sksurv.metrics import concordance_index_censored
from survival_metrics import _step_survival


def km_risk_at(times, events, horizon):
    times=np.asarray(times,float); events=np.asarray(events,bool)
    if not events.any(): return 0.0
    t,s=kaplan_meier_estimator(events,times)
    pos=np.searchsorted(t,horizon,side='right')-1
    return float(1.0-(s[pos] if pos>=0 else 1.0))


def calibration_report(pred, surv, out, horizons=(24.,48.,72.,84.), bins=5):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    t=pred.time_to_event_m.to_numpy(float);e=pred.event_indicator.to_numpy(bool)
    rows=[]
    for horizon in horizons:
        if horizon>=t.max(): raise ValueError(f'Calibration horizon {horizon} exceeds follow-up support')
        risk=1.0-_step_survival(surv,np.array([horizon])).iloc[0].to_numpy(float)
        if len(risk)!=len(t):raise ValueError('Prediction/survival order mismatch')
        # Quantile groups by predicted risk; observed risk is 1-KM, censoring-aware.
        groups=pd.qcut(pd.Series(risk).rank(method='first'),q=min(bins,len(risk)),labels=False)
        fig,ax=plt.subplots(figsize=(5,5))
        for b in sorted(groups.unique()):
            mask=(groups.to_numpy()==b)
            if mask.sum()<2:continue
            if (t[mask]>=horizon).sum()==0:
                # No at-risk observation at horizon: KM tail unsupported.
                continue
            predicted=float(np.mean(risk[mask]));observed=km_risk_at(t[mask],e[mask],horizon)
            rows.append({'horizon_months':horizon,'risk_group':int(b)+1,'n':int(mask.sum()),'predicted_risk':predicted,'observed_km_risk':observed})
            ax.scatter(predicted,observed)
            ax.annotate(str(int(b)+1),(predicted,observed))
        ax.plot([0,1],[0,1],linestyle='--',color='grey');ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted progression risk',ylabel='Observed 1-KM progression risk',title=f'Calibration at {horizon:g} months')
        fig.tight_layout();fig.savefig(out/f'calibration_{int(horizon)}m.png',dpi=180);plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'calibration_predicted_vs_observed.csv',index=False)
    return rows


def bootstrap_and_sensitivity(test_csv, predictions, output, repetitions=1000, seed=2027):
    """Participant-cluster percentile CI for Harrell C; follow-up strata are descriptive."""
    out=Path(output);out.mkdir(parents=True,exist_ok=True)
    original=pd.read_csv(test_csv);ids=original.id.to_numpy();unique=np.unique(ids)
    t=original.time_to_event_m.to_numpy(float);e=original.event_indicator.to_numpy(bool)
    risks={}
    for name,path in predictions.items():
        p=pd.read_csv(path)
        for column in ['id', 'knee']:
            if column not in p or not np.array_equal(p[column].to_numpy(), original[column].to_numpy()):
                raise ValueError(f'Participant-knee alignment failed: {name}, {column}')
        if len(p)!=len(original) or not np.allclose(p.time_to_event_m,t) or not np.array_equal(p.event_indicator.to_numpy(bool),e):raise ValueError(f'Prediction alignment failed: {name}')
        risks[name]=p.log_risk.to_numpy(float)
    rng=np.random.default_rng(seed);ix_map={u:np.flatnonzero(ids==u) for u in unique}
    samples=[]
    for b in range(repetitions):
        sampled=rng.choice(unique,size=len(unique),replace=True)
        ix=np.concatenate([ix_map[u] for u in sampled]); row={'replicate':b}
        for name,r in risks.items():
            try:row[name]=float(concordance_index_censored(e[ix],t[ix],r[ix])[0])
            except ValueError:row[name]=np.nan
        samples.append(row)
    pd.DataFrame(samples).to_csv(out/'participant_bootstrap_replicates.csv',index=False)
    ci=[]
    for name,r in risks.items():
        vals=np.array([x[name] for x in samples]);vals=vals[np.isfinite(vals)]
        if len(vals)<repetitions*0.9:raise ValueError(f'Too few valid bootstrap replicates for {name}')
        point=float(concordance_index_censored(e,t,r)[0]);lo,hi=np.quantile(vals,[.025,.975])
        ci.append({'method':name,'metric':'Harrell C-index','point':point,'ci95_low':float(lo),'ci95_high':float(hi),'valid_replicates':len(vals)})
    if 'CA-TCL' in risks:
        for name in risks:
            if name=='CA-TCL':continue
            delta=np.array([x['CA-TCL']-x[name] for x in samples]);delta=delta[np.isfinite(delta)]
            lo,hi=np.quantile(delta,[.025,.975]);point=next(x['point'] for x in ci if x['method']=='CA-TCL')-next(x['point'] for x in ci if x['method']==name)
            ci.append({'method':f'CA-TCL minus {name}','metric':'paired delta Harrell C-index','point':point,'ci95_low':float(lo),'ci95_high':float(hi),'valid_replicates':len(delta)})
    pd.DataFrame(ci).to_csv(out/'participant_bootstrap_95ci.csv',index=False)
    # Follow-up duration stratification is descriptive and subject to selection bias.
    # NEVER treat these strata as a censoring intervention or causal sensitivity test.
    edges=np.unique(np.quantile(t,[0,1/3,2/3,1]));rows=[]
    if len(edges)>=3:
        for j in range(len(edges)-1):
            mask=(t>=edges[j])&((t<=edges[j+1]) if j==len(edges)-2 else (t<edges[j+1]))
            for name,r in risks.items():
                try:c=float(concordance_index_censored(e[mask],t[mask],r[mask])[0])
                except ValueError:c=np.nan
                rows.append({'method':name,'stratum':j+1,'followup_min':float(edges[j]),'followup_max':float(edges[j+1]),'n':int(mask.sum()),'events':int(e[mask].sum()),'cindex_descriptive':c})
    pd.DataFrame(rows).to_csv(out/'followup_strata_sensitivity_descriptive.csv',index=False)
