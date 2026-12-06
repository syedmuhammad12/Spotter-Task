from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits
from freight import CITIES, MODELS, OPTIONAL, PROBE, RateModel, clean

FOLDS = [('2025-03-01','2025-05-01'), ('2025-05-01','2025-07-01'), ('2025-07-01','2025-09-01')]
HOLDOUT = '2025-09-01'


def locate(root, filename):
    
    for parent in (root, root/'data'):
        for name in (filename, filename.replace('_','-')):
            if (parent/name).is_file():
                return parent/name
    raise FileNotFoundError(f'{filename} not found in {root} or its data subfolder')


def metrics(y, p):
    
    y = np.asarray(y)
    p = np.asarray(p)
    err = p-y
    ae = np.abs(err)
    return dict(n=len(y), mae=ae.mean(), rmse=np.sqrt(np.mean(err**2)), median_ae=np.median(ae),
                p90_ae=np.quantile(ae,.9), wape_pct=100*ae.sum()/np.abs(y).sum(),
                bias=err.mean(), r2=r2_score(y,p) if len(y)>1 else None)


def audit(raw, frame):
    
    out = dict(rows=len(frame), date_min=str(frame.date.min().date()), date_max=str(frame.date.max().date()),
               duplicate_ids=int(raw.load_id.duplicated().sum()), duplicate_features=int(raw.drop(columns=['load_id','posted_rate'],errors='ignore').duplicated().sum()),
               missing_weight=int(raw.weight.isna().sum()), nonpositive_weight=int(raw.weight.le(0).sum()),
               missing_market=int(raw.market_index.isna().sum()), distinct_lanes=int(frame[['pickup','delivery']].drop_duplicates().shape[0]),
               cities=len(set(frame.pickup)|set(frame.delivery)), equipment=frame.equipment.value_counts().to_dict())
    return out


def time_fold(f, start, end):
    
    a=f[f.date < start].reset_index(drop=True)
    b=f[(f.date>=start)&(f.date<end)].reset_index(drop=True)
    assert len(a) and len(b) and a.date.max()<b.date.min()
    return a,b


def compare(f, results):
    
    records = []
    by_model = {n: [] for n in [*MODELS,PROBE]}
    
    for start, end in FOLDS:
        a,b=time_fold(f,start,end)
        fitted={}
        for name in [*MODELS,PROBE]:
            if name=='Blended RPM':
                p=.75*fitted['Recent-level additive']+.25*fitted['Boosted trees']
            else:
                p=RateModel(name).fit(a).predict(b)
            fitted[name]=p
            xy=(b.posted_rate.to_numpy(),p)
            by_model[name].append(xy)
            records.append(dict(model=name, first_test=start, train_n=len(a), **metrics(*xy)))
        print(f'Completed forward fold: {start} to {end} (exclusive)',flush=True)
    
    pd.DataFrame(records).to_csv(results/'folds.csv',index=False)
    table = pd.DataFrame([dict(model=n, eligible=n!=PROBE, **metrics(*[np.concatenate(x) for x in zip(*v)])) for n,v in by_model.items()]).sort_values('mae')
    table.to_csv(results/'comparison.csv',index=False)
    return table.loc[table.eligible,'model'].iloc[0]


def lane_masks(a,b):
    
    known=set(a.pickup)|set(a.delivery)
    new=~b.pickup.isin(known)|~b.delivery.isin(known)
    seen=pd.MultiIndex.from_frame(b[list(CITIES)]).isin(pd.MultiIndex.from_frame(a[list(CITIES)]))
    return new, ~seen


def masked(f):
    return clean(f.drop(columns=OPTIONAL,errors='ignore'))


def evaluate(f, choice, results):
    
    a,b=time_fold(f,HOLDOUT,'2025-11-01')
    best=RateModel(choice).fit(a)
    p=best.predict(b)
    base=RateModel('Equipment median').fit(a).predict(b)
    y=b.posted_rate.to_numpy()
    rows=[]
    
    def add(label,mask,pred=p):
        if np.any(mask):
            rows.append(dict(segment=label, **metrics(y[mask],pred[mask])))
    
    all_rows=np.ones(len(b),dtype=bool)
    add('All loads',all_rows)
    add('Equipment median (all)',all_rows,base)
    
    for k,v in b.groupby('equipment').groups.items():
        add(k,b.index.isin(v))
    for k,v in b.groupby(b.date.dt.strftime('%Y-%m')).groups.items():
        add(k,b.index.isin(v))
    for k,mask in [('Below 500 mi',b.distance<500),('500 to <1500 mi',b.distance.between(500,1500,inclusive='left')),('1500+ mi',b.distance>=1500),('Weight unavailable',b.weight.isna()),('Market unavailable',b.market_index.isna())]:
        add(k,mask)
    
    _,new_lane=lane_masks(a,b)
    add('Previously seen lane',~new_lane)
    add('Previously unseen lane',new_lane)
    cp=best.predict(masked(b))
    add('Chart-schema simulation',all_rows,cp)
    
    cities=sorted(set(a.pickup)|set(a.delivery))[::8]
    block=a[~a.pickup.isin(cities)&~a.delivery.isin(cities)].reset_index(drop=True)
    hold=b.pickup.isin(cities)|b.delivery.isin(cities)
    
    if hold.any():
        pp=RateModel(choice).fit(block).predict(b[hold].reset_index(drop=True))
        rows.append(dict(segment='Blocked-city stress fit',**metrics(y[hold],pp)))
        add('Same rows; cities available',hold)
    
    table=pd.DataFrame(rows)
    table.to_csv(results/'holdout.csv',index=False)
    
    byday=pd.DataFrame({'date':b.date,'gain':abs(base-y)-abs(p-y)}).groupby('date').gain.agg(['sum','size'])
    rng=np.random.default_rng(17)
    ix=rng.integers(0,len(byday),(2000,len(byday)))
    gains=byday['sum'].to_numpy()[ix].sum(axis=1)/byday['size'].to_numpy()[ix].sum(axis=1)
    ae=np.sort(abs(p-y))
    n_tail=int(np.ceil(.01*len(y)))
    
    return dict(train=len(a),test=len(b),blocked_cities=cities,stress_train=len(block),
                mae_gain_ci95=np.quantile(gains,[.025,.975]).tolist(),top_1pct_abs_error_share_pct=100*ae[-n_tail:].sum()/ae.sum())


def main():
    
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Extracted assessment folder, or its data subfolder')
    parser.add_argument('--out', type=Path, default=Path('.'), help='Destination for predictions & diagnostics')
    parser.add_argument('--scorer', type=Path, help='Optional path to the original score.py')
    args = parser.parse_args()
    root, out = args.data, args.out
    res = out / 'results'
    res.mkdir(exist_ok=True, parents=True)
    paths={n:locate(root,n+'.csv') for n in ['train_test','validation','validation_predictions_template','december_chart_inputs']}
    r,t,template,chart=[pd.read_csv(x) for x in paths.values()]
    f=clean(r)
    test=clean(t)
    
    if 'posted_rate' in test or f.date.max()>=test.date.min():
        raise ValueError('Expected strictly later, unlabeled final loads')
    if len(template)!=len(test) or template.load_id.duplicated().any() or set(template.load_id)!=set(test.load_id):
        raise ValueError('Template ID mismatch')
    
    stats={'files_sha256':{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},'development':audit(r,f),'unlabelled':audit(t,test)}
    new,nl=lane_masks(f,test)
    stats.update(unseen_city_loads=int(new.sum()),unseen_lane_loads=int(nl.sum()),new_cities=sorted((set(test.pickup)|set(test.delivery))-(set(f.pickup)|set(f.delivery))))
    monthly=f.assign(rpm=f.posted_rate/f.distance).groupby(f.date.dt.strftime('%Y-%m'))
    monthly.apply(lambda g: g.rpm.corr(g.quote_signal,method='spearman'),include_groups=False).rename('spearman_quote_vs_rpm').to_csv(res/'quote_stability.csv')
    
    with threadpool_limits(limits=1, user_api='blas'):
        choice=compare(f[f.date<HOLDOUT],res)
        print('Locked by pooled MAE:',choice,flush=True)
        stats['winner']=choice
        stats['holdout']=evaluate(f,choice,res)
        model=RateModel(choice).fit(f)
        preds=pd.Series(model.predict(test),index=test.load_id)
        template['predicted_rate']=template.load_id.map(preds).round(2)
        chart['predicted_rate']=model.predict(clean(chart)).round(2)
    
    template.to_csv(out/'validation_predictions.csv',index=False,float_format='%.2f')
    chart.to_csv(out/'december_predictions.csv',index=False,float_format='%.2f')
    (res/'audit.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
    scorer=args.scorer or next((p for p in [root/'score.py',root.parent/'score.py'] if p.is_file()),None)
    
    if not scorer:
        raise FileNotFoundError('Use --scorer to locate the original assessment score.py')
    subprocess.run([sys.executable,str(scorer),'--predictions',str(out/'validation_predictions.csv'),'--december-predictions',str(out/'december_predictions.csv'),'--output-dir',str(out/'scorer_results')],check=True)


if __name__=='__main__':
    main()
