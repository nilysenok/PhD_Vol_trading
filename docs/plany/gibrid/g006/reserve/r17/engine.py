"""Causal preparation and separately gated evaluation. No execution at import."""
from collections import defaultdict,Counter
from datetime import date
from pathlib import Path
from fractions import Fraction as Q
import json
from model import fit,query,NAMES,RULES
from report import fit_record,aggregate
from artifacts import write,read,sha,encode_prediction,decode_predictions,decode_fit,frozen,json_gz


def bounds(block):
    year=int(block[:4])
    if len(block)==4:return f'{year}-01-01',f'{year+1}-01-01'
    q=int(block[-1]);start=f'{year}-{3*q-2:02d}-01'
    stop=f'{year+1}-01-01' if q==4 else f'{year}-{3*q+1:02d}-01'
    return start,stop


def all_blocks(branch):
    year=int(branch[1:])
    return [f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)]


def histories(old,axis):
    result=[]
    for r in old:
        if len(r['block'])==4:continue
        start,stop=bounds(r['block'])
        label=axis.label(r['ticker'],r['s'],start,stop)
        if label['Y'] is not None:result.append(dict(r,**label))
    return result


def prepare(provider,out):
    if out.exists():raise FileExistsError('preserve first run; output already exists')
    out.mkdir()
    predictions=[];params=[];hashes=[];support=[];prefix_proofs=[]
    for branch in ('E2016','E2018'):
        provider.verify(branch)
        old=[]
        for block in all_blocks(branch):
            cut,stop=bounds(block)
            past=provider.axis(branch,cut)
            history=histories(old,past)
            fits={name:fit(history,cut,name,branch) for name in NAMES}
            counts=past.component_counts(cut)
            dates,prices=provider.prices(branch,block)
            current=[];inputs=[]
            for j,s in enumerate(dates):
                before=provider.axis(branch,s)
                ready=before.ready(s,cut,counts)
                for i,name in enumerate(NAMES):
                    request=dict(branch=branch,block=block,h=22,ticker=name,s=s,
                                 B=float(prices['B'][j][i]),XP=float(prices['XP'][j][i]),
                                 T=float(prices['T'][j][i]),ready_T=bool(ready))
                    if not ready and request['T']!=request['XP']:
                        raise ValueError('canonical T differs from XP while source not ready')
                    current.append(query(fits[name],request));inputs.append(request)
            if not current:raise ValueError('empty canonical block query grid')
            # Refit on a separately physically truncated provider at the actual cut.
            small=provider.axis(branch,cut)
            hsmall=histories(old,small)
            if any(fit(hsmall,cut,n,branch)!=fits[n] for n in NAMES):
                raise ArithmeticError('fit prefix replay changed parameters')
            for s in (dates[0],dates[-1]):
                short=provider.axis(branch,s)
                ready=short.ready(s,cut,counts)
                indexes=[k for k,r in enumerate(current) if r['s']==s]
                for k in indexes:
                    r=dict(inputs[k],ready_T=bool(ready))
                    if query(fits[r['ticker']],r)!=current[k]:raise ArithmeticError('query prefix replay')
                prefix_proofs.append(dict(branch=branch,block=block,s=s,rows=len(indexes),exact=1))
            hashes.extend(frozen(branch,block,current))
            predictions.extend(current)
            params.extend(dict(branch=branch,block=block,h=22,ticker=n,**fit_record(fits[n])) for n in NAMES)
            support.append(dict(branch=branch,block=block,outer=int(len(block)==4),
                                ready_all=all(f.ready for f in fits.values()),
                                minimum_dates=min(f.dates for f in fits.values()),
                                component_direct=counts[0],component_transitions=counts[1]))
            old.extend(inputs)
            print('FROZEN_BLOCK',branch,block,len(current),flush=True)
    write(out/'forecasts.csv.gz',[encode_prediction(r) for r in predictions])
    codecols=('branch','block','h','ticker','s','codeS0','codeS1','codeSE','ready_T','ready_meta','var_b_positive','eta_zero')
    write(out/'codes.csv.gz',[{k:r[k] for k in codecols} for r in predictions])
    write(out/'coefficients.csv.gz',params);write(out/'frozen.csv.gz',hashes)
    if len(hashes)!=162 or len(params)!=306:raise ValueError('fixed preparation scope')
    admitted=True
    for branch,required in (('E2016',3),('E2018',9)):
        sub=[r for r in support if r['branch']==branch]
        outer=next(r for r in sub if r['outer'])
        admitted &= outer['ready_all'] and sum(r['ready_all'] for r in sub if not r['outer'])>=required
    json_gz(out/'PREPARATION.json.gz',dict(admitted=bool(admitted),support=support,prefix=prefix_proofs,
                                         attempts=0,full_openings=0,test2019_openings=0))
    seal={name:sha(out/name) for name in ('forecasts.csv.gz','codes.csv.gz','coefficients.csv.gz','frozen.csv.gz')}
    json_gz(out/'FORECAST_SEAL.json.gz',seal)
    print('OWN_FORECASTS_FROZEN',len(predictions),bool(admitted),flush=True)
    return bool(admitted)


def evaluate(provider,out):
    import gzip
    with gzip.open(out/'FORECAST_SEAL.json.gz','rt') as f:seal=json.load(f)
    if any(sha(out/name)!=value for name,value in seal.items()):raise ValueError('forecast seal mismatch')
    with gzip.open(out/'PREPARATION.json.gz','rt') as f:prep=json.load(f)
    if not prep['admitted']:raise PermissionError('preliminary history support failed: no new loss opening')
    predicted=decode_predictions(read(out/'forecasts.csv.gz'))
    params=read(out/'coefficients.csv.gz');blocks={}
    for r in predicted:blocks.setdefault((r['branch'],r['block']),dict(rows=[],fits={}))['rows'].append(r)
    for r in params:blocks[r['branch'],r['block']]['fits'][r['ticker']]=decode_fit(r)
    for branch in ('E2016','E2018'):provider.verify_targets(branch)
    for (branch,block),bundle in blocks.items():
        start,stop=bounds(block);axis=provider.axis(branch,stop)
        for r in bundle['rows']:r.update(axis.label(r['ticker'],r['s'],start,stop))
        counts=Counter(r['ticker'] for r in bundle['rows'] if r['status']=='ok')
        for r in bundle['rows']:
            if r['status']=='ok':r.update(num=1,den=17*counts[r['ticker']])
            else:r.update(num='',den='')
    result=aggregate(blocks)
    mapping=dict(ledger='R17_EARLY_LEDGER',dates='dates',decision='decision',verdict='verdict',
                 coverage='coverage',feature_prediction='feature_prediction')
    for key,name in mapping.items():
        columns=['branch','block','h','rule','tp','gain','gain_lo','gain_hi'] if key=='dates' and not result[key] else None
        write(out/(name+'.csv.gz'),result[key],columns)
    files=[dict(file=p.name,sha256=sha(p)) for p in sorted(out.iterdir())]
    write(out/'manifest.csv.gz',files)
    print('OWN_RESULTS_FROZEN','ledger900','attempts108',flush=True)
    return result
