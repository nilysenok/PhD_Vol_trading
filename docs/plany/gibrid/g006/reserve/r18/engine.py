"""Global two-branch prepare barrier before any new evaluation."""
from collections import Counter
from constants import NAMES,ESTIMATES,all_blocks,bounds
from model import fit
from prediction import query
from status import preliminary,row_q,row_u
from artifacts import write,read,sha,encode_fit,decode_fit,encode_prediction,decode_predictions,frozen,json_gz


def histories(old,axis):
    result=[]
    for r in old:
        if len(r['block'])==4:continue
        start,stop=bounds(r['block']);label=axis.label(r['ticker'],r['s'],start,stop)
        if label['Y'] is not None:result.append(dict(r,**label))
    return result


def requests(branch,block,s,j,prices,state):
    return [dict(branch=branch,block=block,h=22,ticker=name,s=s,d=state['d'],
                 B=float(prices['B'][j][i]),XP=float(prices['XP'][j][i]),T=float(prices['T'][j][i]),
                 ready_T=state['ready_T'],z=state['z'][name],z_next=state['z'][NAMES[(i+1)%17]])
            for i,name in enumerate(NAMES)]


def preparation_summary(branch,block,rows,fits,counts):
    u=[r for r in rows if row_u(r)]
    return dict(stage='prepare',branch=branch,block=block,h=22,outer=int(block==branch[1:]),
                fit_all=all(f.ready for f in fits.values()),minimum_dates=min(f.dates for f in fits.values()),
                n_query=len(rows),n_readyT=sum(r['ready_T'] for r in rows),n_ready_meta=sum(r['ready_meta'] for r in rows),
                n_active=sum(r['active'] for r in rows),n_Qh=sum(row_q(r) for r in rows),n_Uh=len(u),
                n_Uh_names=len({r['ticker'] for r in u}),component_direct=counts[0],component_transitions=counts[1])


def prepare(provider,out):
    if out.exists():raise FileExistsError('preserve original output')
    out.mkdir();predictions=[];parameters=[];hashes=[];support=[];prefix_proofs=[]
    for branch in ('E2016','E2018'):
        provider.verify(branch);old=[]
        for block in all_blocks(branch):
            cut,stop=bounds(block);past=provider.axis(branch,cut)
            history=histories(old,past);fits={n:fit(history,cut,n,branch) for n in NAMES}
            counts=past.component_counts(cut);dates,prices=provider.prices(branch,block)
            current=[];inputs=[]
            for j,s in enumerate(dates):
                state=provider.axis(branch,s).state(s,cut,counts)
                now=requests(branch,block,s,j,prices,state)
                if not state['ready_T'] and any(r['T']!=r['XP'] for r in now):
                    raise ValueError('canonical T changed while unready')
                current.extend(query(fits[r['ticker']],r) for r in now);inputs.extend(now)
            if not current:raise ValueError('empty canonical query grid')
            small=provider.axis(branch,cut);hsmall=histories(old,small)
            if any(fit(hsmall,cut,n,branch)!=fits[n] for n in NAMES):raise ArithmeticError('physical cut fit replay')
            for j in (0,len(dates)-1):
                s=dates[j];state=provider.axis(branch,s).state(s,cut,counts)
                restored=[query(fits[r['ticker']],r) for r in requests(branch,block,s,j,prices,state)]
                if restored!=[r for r in current if r['s']==s]:raise ArithmeticError('physical source query replay')
                prefix_proofs.append(dict(branch=branch,block=block,s=s,rows=17,exact=1))
            support.append(preparation_summary(branch,block,current,fits,counts))
            predictions.extend(current);hashes.extend(frozen(branch,block,current))
            parameters.extend(encode_fit(fits[n],block) for n in NAMES);old.extend(inputs)
            print('FROZEN_BLOCK',branch,block,len(current),flush=True)
    write(out/'forecasts.csv.gz',[encode_prediction(r) for r in predictions])
    cols=('branch','block','h','ticker','s',*('codeS_'+k for k in ESTIMATES),'ready_T','ready_meta','active')
    write(out/'codes.csv.gz',[{k:r[k] for k in cols} for r in predictions])
    write(out/'coefficients.csv.gz',parameters);write(out/'frozen.csv.gz',hashes)
    if len(parameters)!=306 or len(hashes)!=216:raise ValueError('registered preparation scope')
    seal={name:sha(out/name) for name in ('forecasts.csv.gz','codes.csv.gz','coefficients.csv.gz','frozen.csv.gz')}
    json_gz(out/'FORECAST_SEAL.json.gz',seal)
    replay=provider.replay(predictions,out)
    admitted,details=preliminary(support)
    json_gz(out/'PREPARATION.json.gz',dict(admitted=admitted,support=support,branches=details,prefix=prefix_proofs,
                                         replay=replay,attempts=0,full_openings=0,test2019_openings=0))
    write(out/'coverage_prepare.csv.gz',support)
    print('OWN_FORECASTS_FROZEN',len(predictions),admitted,flush=True)
    return admitted


def evaluate(provider,out,evaluation_permission=None):
    from admission import evaluation_gate
    from report import aggregate
    prep,seal=evaluation_gate(out,evaluation_permission)
    predicted=decode_predictions(read(out/'forecasts.csv.gz'));params=read(out/'coefficients.csv.gz');blocks={}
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
    result=aggregate(blocks,seal['coefficients.csv.gz'])
    for key,name in dict(ledger='R18_EARLY_LEDGER',decision='decision',verdict='verdict',dates='dates',
                         feature_prediction='feature_prediction',price_diagnostics='price_diagnostics').items():
        cols=['branch','block','h','menu','comparison','tp','D','D_lo','D_hi','D_status','D_reason'] if key=='dates' and not result[key] else None
        write(out/(name+'.csv.gz'),result[key],cols)
    write(out/'coverage.csv.gz',prep['support']+result['coverage'])
    write(out/'manifest.csv.gz',[dict(file=p.name,sha256=sha(p)) for p in sorted(out.iterdir())])
    print('OWN_RESULTS_FROZEN','ledger1728','attempts144','new108','repeat36',flush=True)
    return result
