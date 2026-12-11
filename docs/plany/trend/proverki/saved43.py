"""Independent saved43 orig17/graph/selection/metadata-only historical overlap."""
import json,hashlib,csv
from pathlib import Path
import numpy as np,pandas as pd
from own43_core import TICKERS
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
RUN=Path('/tmp/trend43_run');CEL=RUN/'docs/plany/trend/cel'
BASE='S4-H4-p40-m3-L-f0+mf100e50+hDN50+ch126a63top3wS50+dv'
SPEC={'G43A':((63,126),(0,2)),'G43B':((10,20),(50,75)),'G43C':((63,126),(5,10))}
START=pd.Timestamp('2015-01-05');END=pd.Timestamp('2021-12-30');READS=[]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def name(f,x,y,suffix):
    token={'G43A':'tre','G43B':'ove','G43C':'hage'}[f]+str(x)+('a' if f=='G43C' else 'q')+str(y)
    return BASE[:-3].replace('+mf100e50','+'+token+'+mf100e50')+suffix


def read_path(path):
    filt=[('date','>=',START),('date','<',pd.Timestamp('2021-12-31'))]
    q=pd.read_parquet(path,filters=filt)
    assert len(q) and pd.Timestamp(q.date.max())<=END
    assert not q.duplicated(['date','ticker']).any()
    assert np.isfinite(q[['pos','g_close','g_next','cost','entries']].to_numpy(float)).all()
    READS.append({'path':str(path),'filters':str(filt),'min':str(q.date.min()),'max':str(q.date.max())})
    return q


def read(n):return read_path(CEL/n/'daily.parquet')


def shares(q):
    assert set(q.ticker)==set(TICKERS);per=[]
    for t in TICKERS:
        z=q[q.ticker==t];assert len(z)>=30
        live=abs(z.pos.to_numpy())>0;n=int(live.sum());v=round(100*float(np.mean((z.g_close-z.cost).to_numpy()[live]>0)),1) if n else 0.
        per.append({'ticker':t,'days':n,'wr':v})
    active=[p['wr'] for p in per if p['days']];large=[p['wr'] for p in per if p['days']>=30]
    return {'orig17':float(np.mean([p['wr'] for p in per])),'active':float(np.mean(active)) if active else 0.,
            'without_lt30':float(np.mean(large)) if large else None,'active_count':len(active),'individual':per}


def daily(q):
    p=q.assign(live=abs(q.pos)>0).groupby('date').live.max()
    net=(q.g_close-q.cost).groupby(q.date).sum()/17
    return pd.DataFrame({'live':p,'net':net})


def historical(q):
    # This read explicitly projects only neutral num/s4 metadata, never gate return series.
    wh=pd.read_csv(ROOT/'docs/plany/trend/cel/vorota.csv',usecols=['num','s4'])
    assert len(wh)==122 and wh.num.tolist()==list(range(1,123))
    unique=wh.drop_duplicates('s4');a=daily(q);out=[]
    roots=[Path('/tmp/trend38_restored_development'),ROOT/'docs/plany/trend/cel',
           ROOT/'docs/plany/trend/cel/otkr_razrabotka',Path('/tmp/trend38_run/docs/plany/trend/cel')]
    for _,r in unique.iterrows():
        paths=[p/r.s4/'daily.parquet' for p in roots];found=next((p for p in paths if p.exists()),None)
        if found is None:raise FileNotFoundError('Historical train missing: '+r.s4)
        b=daily(read_path(found));aa,bb=a.align(b,join='inner')
        union=int((aa.live|bb.live).sum());common=float((aa.live&bb.live).sum()/union) if union else 0.
        corr=float(np.corrcoef(aa.net,bb.net)[0,1]) if min(aa.net.std(),bb.net.std())>0 else -1.
        out.append({'opening_first':int(r.num),'name':r.s4,'path':str(found),'common_days':common,'correlation':corr,'blocked':common>=.99 and corr>=.99})
    return {'opening_rows':len(wh),'distinct_names':len(unique),'checked':len(out),'missing':[],
            'blocked_by':[p for p in out if p['blocked']],'comparisons':out}


def audit():
    prior=(ROOT/'docs/plany/trend/cel/reestr.csv').read_bytes();after=(CEL/'reestr.csv').read_bytes()
    assert hashlib.sha256(prior).hexdigest()=='eb08972f86fd68caab2544a6654b912c01d177b850f63e0911e4994628f73175'
    assert after.startswith(prior)
    df=pd.read_csv(CEL/'reestr.csv',float_precision='round_trip');own=df[df.krug==43]
    assert len(df)==2553 and len(own)==24 and own.num.tolist()==list(range(2530,2554))
    expected=[(name(f,x,y,s),f,x,y,s) for s in ('+dv','') for f,(xx,yy) in SPEC.items() for x in xx for y in yy]
    assert own.name.tolist()==[p[0] for p in expected]
    side=pd.read_csv(CEL/'selection43.csv',float_precision='round_trip',keep_default_na=False)
    assert len(side)==24 and set(side.name)==set(own.name)
    base=read(BASE);control=shares(base)['orig17'];assert control==51.882352941176464
    ctrl=json.loads((CEL/'control43.json').read_text());assert ctrl['wr_orig']==control and ctrl['sha256']==sha(CEL/BASE/'daily.parquet')
    details=[];error=0.
    for n,f,x,y,suffix in expected:
        r=own[own.name==n].iloc[0];sc=side[side.name==n].iloc[0];q=read(n);v=shares(q)
        cols=['date','ticker','pos','g_close','cost'];aa=q[cols].sort_values(['date','ticker']).reset_index(drop=True);bb=base[cols].sort_values(['date','ticker']).reset_index(drop=True)
        dup=all(np.array_equal(aa[k],bb[k]) for k in cols)
        lag=[max(0.,(.92-r.sharpe)/.92),max(0.,(14.8-r.ret_k)/14.8),max(0.,(abs(r.dd)-28)/28),max(0.,(52.2-v['orig17'])/52.2)]
        admitted=bool(min(r.sharpe,r.sharpe_h1,r.sharpe_h2)>0 and r.sharpe_next>=.5*r.sharpe)
        eligible=bool(admitted and min(r.sharpe,r.sharpe_h1,r.sharpe_h2)>=.92 and r.ret_k>=14.8 and v['orig17']>=control and not dup)
        assert admitted==bool(r.admitted) and eligible==bool(sc.eligible) and bool(sc.orig_goals_met)==(max(lag)==0)
        for col,val in [('wr_orig',v['orig17']),('wr_t',v['active']),('mera_orig_k',max(lag)),('lag_sharpe',lag[0]),('lag_ret_calendar',lag[1]),('lag_dd',lag[2]),('lag_wr_orig',lag[3])]:error=max(error,abs(float(sc[col])-val))
        error=max(error,abs(r.wr-v['orig17']),abs(r.wr_t-v['active']))
        details.append({'name':n,'family':f,'x':x,'y':y,'suffix':suffix,'num':int(r.num),'shares':v,'lags':lag,'measure':max(lag),'eligible':eligible,
                        'exact_base_duplicate':dup,'sharpe_metadata':float(r.sharpe),'h1_metadata':float(r.sharpe_h1),'h2_metadata':float(r.sharpe_h2),
                        'next_metadata':float(r.sharpe_next),'ret_calendar_metadata':float(r.ret_k),'dd_metadata':float(r.dd),'saved_reason':sc.reason})
    for p in details:
        edges=[a for a in details if a['family']==p['family'] and a['suffix']==p['suffix'] and ((a['x']!=p['x'])+(a['y']!=p['y'])==1)]
        assert len(edges)==2;p['neighbours']=[a['name'] for a in edges];p['K']=float(np.mean([p['measure']]+[a['measure'] for a in edges]))
        error=max(error,abs(float(side[side.name==p['name']].iloc[0].K_orig_k)-p['K']))
    assert error<1e-8
    ordered={};overlaps={};selected={}
    for f in SPEC:
        choices=[p for p in details if p['family']==f and p['suffix']=='+dv' and p['eligible']];queue=[]
        while choices:
            low=min(p['K'] for p in choices);ties=[p for p in choices if p['K']==low or p['K']-low<.005]
            # Within these fixed families descriptor complexity is identical; num resolves any exact Sh tie.
            chosen=min(ties,key=lambda p:(-p['sharpe_metadata'],p['num']));queue.append(chosen);choices.remove(chosen)
        ordered[f]=[p['name'] for p in queue]
        for p in queue:
            ov=historical(read(p['name']));overlaps[p['name']]=ov
            if not ov['blocked_by']:selected[f]=p;break
    return {'prefix_exact':True,'registry_previous':2529,'registry_new':24,'registry_total':2553,'registry_sha256':sha(CEL/'reestr.csv'),
            'control_orig17':control,'sidecar_max_abs_error':error,'points':details,'ordered_dv_before_overlap':ordered,'overlap':overlaps,'selected':selected,'reads':READS}
