"""Independent saved-development audit42; no signals/models/gates executed."""
import sys,json,re,hashlib,csv
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
RUN=Path('/tmp/trend42_run');CEL=RUN/'docs/plany/trend/cel'
OLD=Path('/tmp/trend41_run/docs/plany/trend/cel')
BASE='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv'
SPEC={'G42A':((2,4),(50,75)),'G42B':((20,60),(2,4)),'G42C':((5,10),(1,2))}
READS=[]

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def canonical(f,a,b,suffix):
    token={'G42A':'wste','G42B':'pche','G42C':'rte'}[f]+str(a)+{'G42A':'q','G42B':'k','G42C':'p'}[f]+str(b)
    return BASE[:-3].replace('+mf100e50','+'+token+'+mf100e50')+suffix

def read(name):
    p=CEL/name/'daily.parquet'
    filters=[('date','>=',pd.Timestamp('2015-01-05')),('date','<',pd.Timestamp('2021-12-31'))]
    q=pd.read_parquet(p,filters=filters)
    assert len(q) and pd.Timestamp(q.date.max())<=pd.Timestamp('2021-12-30')
    assert not q.duplicated(['date','ticker']).any()
    assert np.isfinite(q[['pos','g_close','g_next','cost','entries']].to_numpy(float)).all()
    READS.append({'name':name,'filters':str(filters),'min':str(q.date.min()),'max':str(q.date.max())})
    return q

def shares(q,tickers):
    assert set(q.ticker)==set(tickers) and len(tickers)==17
    detail=[]
    for t in tickers:
        z=q[q.ticker==t];assert len(z)>=30
        live=np.abs(z.pos.to_numpy())>0;count=int(live.sum())
        wr=round(100*float(np.mean((z.g_close-z.cost).to_numpy()[live]>0)),1) if count else 0.
        detail.append({'ticker':t,'days':count,'wr':wr})
    active=[x['wr'] for x in detail if x['days']>0]
    large=[x['wr'] for x in detail if x['days']>=30]
    return {'orig17':float(np.mean([x['wr'] for x in detail])),
            'active':float(np.mean(active)) if active else 0.,
            'without_lt30':float(np.mean(large)) if large else None,
            'active_count':len(active),'small_positive_count':sum(0<x['days']<30 for x in detail),'individual':detail}

def run(output):
    registry=CEL/'reestr.csv';before=(OLD/'reestr.csv').read_bytes();after=registry.read_bytes()
    assert after.startswith(before)
    df=pd.read_csv(registry,float_precision='round_trip')
    previous=pd.read_csv(OLD/'reestr.csv',float_precision='round_trip')
    assert len(previous)==2505 and len(df)==2529
    side=pd.read_csv(CEL/'selection42.csv',float_precision='round_trip',keep_default_na=False)
    expected=[(canonical(f,a,b,s),f,a,b,s) for s in ('+dv','') for f,(aa,bb) in SPEC.items() for a in aa for b in bb]
    own=df[df.krug==42].copy()
    assert own.name.tolist()==[x[0] for x in expected] and len(own)==len(side)==24
    assert own.num.tolist()==list(range(2506,2530)) and set(side.name)==set(own.name)
    base=read(BASE);tickers=sorted(base.ticker.unique());control=shares(base,tickers)['orig17']
    with open('/tmp/trend38_opened_names.csv') as f:opened=list(csv.DictReader(f))
    assert len(opened)==121 and set(opened[0])=={'num','s4'} and max(int(x['num']) for x in opened)==121
    base_openings=[int(x['num']) for x in opened if x['s4']==BASE]
    assert base_openings==[120]
    saved_control=json.loads((CEL/'control42.json').read_text())
    assert control==saved_control['wr_orig'] and sha(CEL/BASE/'daily.parquet')==saved_control['sha256']
    points=[];error=0.
    for name,f,a,b,suffix in expected:
        r=own[own.name==name].iloc[0];saved=side[side.name==name].iloc[0]
        assert np.isfinite(r[['sharpe','sharpe_h1','sharpe_h2','sharpe_next','ret_k','dd']].to_numpy(float)).all()
        q=read(name);v=shares(q,tickers)
        cols=['date','ticker','pos','g_close','cost']
        a_frame=q[cols].sort_values(['date','ticker']).reset_index(drop=True)
        b_frame=base[cols].sort_values(['date','ticker']).reset_index(drop=True)
        duplicate=all(np.array_equal(a_frame[k].values,b_frame[k].values) for k in cols)
        duplicate_overlap=None
        if duplicate:
            live_a=q.assign(live=abs(q.pos)>0).groupby('date').live.max()
            live_b=base.assign(live=abs(base.pos)>0).groupby('date').live.max()
            common=float((live_a&live_b).sum()/(live_a|live_b).sum())
            net_a=(q.g_close-q.cost).groupby(q.date).sum()/17
            net_b=(base.g_close-base.cost).groupby(base.date).sum()/17
            assert min(net_a.std(),net_b.std())>0
            correlation=float(np.corrcoef(net_a,net_b)[0,1])
            assert common>=.99 and correlation>=.99
            duplicate_overlap={'frozen_openings':base_openings,'common_days':common,'correlation':correlation}
        lags={'sharpe':max(0.,(.92-r.sharpe)/.92),'ret':max(0.,(14.8-r.ret_k)/14.8),
              'dd':max(0.,(abs(r.dd)-28.)/28.),'wr':max(0.,(52.2-v['orig17'])/52.2)}
        admitted=bool(r.sharpe>0 and r.sharpe_h1>0 and r.sharpe_h2>0 and r.sharpe_next>=.5*r.sharpe)
        eligible=bool(admitted and min(r.sharpe,r.sharpe_h1,r.sharpe_h2)>=.92 and r.ret_k>=14.8 and v['orig17']>=control and not duplicate)
        assert admitted==bool(r.admitted) and eligible==bool(saved.eligible)
        assert saved.orig_goals_met==(max(lags.values())==0.)
        for col,val in [('wr_orig',v['orig17']),('wr_t',v['active']),('mera_orig_k',max(lags.values())),
                        ('lag_sharpe',lags['sharpe']),('lag_ret_calendar',lags['ret']),('lag_dd',lags['dd']),('lag_wr_orig',lags['wr'])]:
            error=max(error,abs(float(saved[col])-val))
        for col,val in [('wr',v['orig17']),('wr_t',v['active'])]:error=max(error,abs(float(r[col])-val))
        points.append({'name':name,'family':f,'x':a,'y':b,'suffix':suffix,'num':int(r.num),
                       'shares':v,'sharpe_metadata':float(r.sharpe),'h1_metadata':float(r.sharpe_h1),'h2_metadata':float(r.sharpe_h2),
                       'ret_calendar_metadata':float(r.ret_k),'dd_metadata':float(r.dd),'lags':lags,'mera':max(lags.values()),
                       'eligible':eligible,'failures':([key for key,condition in [('admitted',not admitted),('full/halves Sharpe',min(r.sharpe,r.sharpe_h1,r.sharpe_h2)<.92),('calendar income',r.ret_k<14.8),('orig17 below control',v['orig17']<control),('base duplicate',duplicate)] if condition]),'exact_base_duplicate':duplicate,'duplicate_overlap':duplicate_overlap,'reason_saved':saved.reason})
    for p in points:
        edges=[x for x in points if x['family']==p['family'] and x['suffix']==p['suffix'] and ((x['x']!=p['x'])+(x['y']!=p['y'])==1)]
        assert len(edges)==2
        p['neighbours']=[x['name'] for x in edges]
        p['K']=float(np.mean([p['mera']]+[x['mera'] for x in edges]))
        error=max(error,abs(float(side[side.name==p['name']].iloc[0].K_orig_k)-p['K']))
    assert error<1e-8
    dv=[p for p in points if p['suffix']=='+dv']
    assert len(dv)==12
    eligible_dv=[p for p in dv if p['eligible']]
    if eligible_dv:raise RuntimeError('Eligible42 found: independent overlap and whole17 simulation required before any verdict: '+str([p['name'] for p in eligible_dv]))
    inputs=json.loads((RUN/'inputs.json').read_text());legacy={}
    for source,digest in inputs.items():
        if source.endswith('daily.parquet'):
            name=Path(source).parent.name
            legacy[name]={'old_sha256':digest,'saved_sha256':sha(CEL/name/'daily.parquet')}
            assert legacy[name]['saved_sha256']==digest
    reads=[json.loads(line) for line in (RUN/'reads.jsonl').read_text().splitlines()]
    assert reads and all('2021-12-3' in r['filters'] for r in reads)
    closed=json.loads((RUN/'closed_source_hashes.json').read_text())
    source_count=len(closed)
    for path,digest in closed.items():assert sha(path)==digest,'frozen source changed: '+path
    result={'verdict':'NO CANDIDATES: zero dv passes all independently recomputed eligibility conditions; no whole-model simulation required',
            'control_orig17':control,'sidecar_max_abs_error':error,'eligible_dv':0,'fullsim_executed':False,
            'registry':{'previous':2505,'new':24,'total':2529,'prefix_exact':True,'prefix_sha256':hashlib.sha256(before).hexdigest(),'sha256':sha(registry)},
            'saved_legacy_controls':legacy,'author_recorded_frozen_source_count':source_count,
            'author_read_log_entries':len(reads),'own_reads':READS,'points':points,
            'limits':'No independent reconstruction of all24 trading models/Sharpe/return/DD; these are registry metadata. No qualified candidate, so no full model/causal corruption run or overlap needed. No2022+ bars or gate variants read.'}
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('points','own_reads')},ensure_ascii=False,indent=2))

if __name__=='__main__':run(sys.argv[1])
