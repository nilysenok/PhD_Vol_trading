"""Prepared SAME B20 IRAO diagnostic. No execution before separate parent GO."""
import argparse,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_trend')
RAW=ROOT/'moex_volatility/results/final/strategies/data/ohlcv_hourly_full.parquet'
NAME='S4-H4-p40-m3-L-f0+ove20q50+mf100e50+hDN50+ch126a63top3wS50+dv'
SAVED=ROOT/'docs/plany/trend/cel'/NAME/'daily.parquet'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stat(path):
    s=Path(path).stat();return (s.st_size,s.st_mtime_ns,s.st_ctime_ns,s.st_ino,s.st_dev)


def execute(manifest):
    import numpy as np
    import pandas as pd
    # Exactly one raw read, original history retained for base-state seed.
    filters=[('datetime','<',pd.Timestamp('2021-12-31')),('ticker','==','IRAO')]
    rawstat=stat(RAW);savestat=stat(SAVED)
    assert list(rawstat)==manifest['raw_input_expected_stat'],'Raw source differs from accepted43 source'
    h=pd.read_parquet(RAW,columns=['ticker','datetime','open','high','low','close'],filters=filters)
    assert set(h.ticker)=={'IRAO'} and h.datetime.notna().all()
    assert h.datetime.max()<pd.Timestamp('2021-12-31') and not h.datetime.duplicated().any()
    h=h.sort_values('datetime').reset_index(drop=True);h['day']=h.datetime.dt.normalize()
    values=h[['open','high','low','close']].to_numpy(float)
    assert np.isfinite(values).all() and (values>0).all()
    assert ((h.low<=h[['open','close']].min(axis=1))&(h.high>=h[['open','close']].max(axis=1))).all()
    # SAME existing data aggregation: D uses hours10..18; H4 uses blocks4 per day.
    agg=dict(open=('open','first'),high=('high','max'),low=('low','min'),close=('close','last'))
    daily=h[h.datetime.dt.hour.between(10,18)].groupby('day',sort=True).agg(**agg).reset_index()
    group=h.groupby('day',sort=True).cumcount()//4
    four=h.groupby(['day',group],sort=True).agg(timestamp=('datetime','first'),**agg).reset_index(level=1,drop=True).reset_index()
    c=four.close.to_numpy();hi=four.high.to_numpy();lo=four.low.to_numpy();n=len(c)
    tr=np.r_[hi[0]-lo[0],np.maximum(hi[1:]-lo[1:],np.maximum(abs(hi[1:]-c[:-1]),abs(lo[1:]-c[:-1])))]
    atr=pd.Series(tr).rolling(40).mean().to_numpy();band=np.zeros(n,bool)
    upper=(hi[40]+lo[40])/2+3*atr[40];lower=(hi[40]+lo[40])/2-3*atr[40]
    on=c[40]>upper;band[40]=on
    for i in range(41,n):
        u=(hi[i]+lo[i])/2+3*atr[i];l=(hi[i]+lo[i])/2-3*atr[i]
        if u<upper or c[i-1]>upper:upper=u
        if l>lower or c[i-1]<lower:lower=l
        on=not(c[i]<lower) if on else c[i]>upper;band[i]=on
    hh=pd.Series(h.high).rolling(50).max().shift().to_numpy();ll=pd.Series(h.low).rolling(50).min().shift().to_numpy()
    hourly=np.zeros(len(h),bool);on=False
    for i in range(len(h)):
        on=not(h.close.iloc[i]<ll[i]) if on else h.close.iloc[i]>hh[i];hourly[i]=on
    within=h.groupby('day',sort=True).cumcount().to_numpy()
    ends=np.r_[np.flatnonzero(within%4==0)[1:]-1,len(h)-1]
    chan=hourly[ends];assert len(chan)==n
    base=np.zeros(n,bool);on=False
    for i in range(n):
        on=bool(band[i] or chan[i]) if on else bool(band[i] and chan[i]);base[i]=on
    days=daily.day.to_numpy().astype('datetime64[D]');bday=four.day.to_numpy().astype('datetime64[D]')
    steps=np.full(len(daily),np.nan);rolling=steps.copy();boundary=np.datetime64('2015-01-20')
    for i in range(1,len(daily)):
        a,z=daily.iloc[i-1],daily.iloc[i]
        union=max(a.high,z.high)-min(a.low,z.low)
        steps[i]=max(0.,min(a.high,z.high)-max(a.low,z.low))/union if union else 1.
    for i in range(20,len(daily)):rolling[i]=sum(steps[i-19:i+1])/20
    starts=np.flatnonzero(base&~np.r_[False,base[:-1]])
    stops=np.flatnonzero(base&~np.r_[base[1:],False]);assert len(starts)==len(stops)
    phases=[];details=[]
    for first,last in zip(starts,stops):
        k=int(np.searchsorted(days,bday[first],side='left'))-1
        known=k>=20 and np.isfinite(rolling[k]);accepted=bool(known and rolling[k]<=.50)
        pairs=[]
        if known:
            for i in range(k-19,k+1):
                pairs.append({'before':str(days[i-1]),'after':str(days[i]),'overlap':float(steps[i]),
                              'known_boundary_crossed':bool(days[i-1]<boundary<=days[i])})
        cross=any(x['known_boundary_crossed'] for x in pairs)
        carries=bool(bday[first]<boundary<=bday[last])
        phase={'start_bar':int(first),'end_bar':int(last),'start_timestamp':str(four.timestamp.iloc[first]),
               'last_bar_timestamp':str(four.timestamp.iloc[last]),'start_day':str(bday[first]),'end_day':str(bday[last]),
               'previous_own_day':str(days[k]) if k>=0 else None,'history_complete':bool(known),
               'overlap20_at_decision':float(rolling[k]) if known else None,'accepted_quality_gate':accepted,
               'decision_window_crosses_known_units':cross,'inherited_base_phase_carries_boundary':carries}
        phases.append(phase)
        if cross or carries:details.append({**phase,'decision_pairs20':pairs})
    # Literal saved same-variant context only. No strategy P&L or counterfactual calculation.
    sf=[('date','<',pd.Timestamp('2021-12-31')),('date','==',pd.Timestamp('2015-01-20')),('ticker','==','IRAO')]
    saved=pd.read_parquet(SAVED,columns=['date','ticker','pos','g_close','g_next','cost','entries','scale'],filters=sf)
    assert len(saved)==1 and set(saved.ticker)=={'IRAO'} and pd.Timestamp(saved.date.iloc[0])==pd.Timestamp('2015-01-20')
    ctx=saved.iloc[0].to_dict();ctx['date']=str(ctx['date'])
    assert stat(RAW)==rawstat and stat(SAVED)==savestat
    return {'status':'TARGETED_TRACE_ONLY_PENDING_PARENT_DECISION','candidate':NAME,'ticker':'IRAO','window':20,'threshold':.50,
            'raw_read':{'path':str(RAW),'filters':str(filters),'rows':len(h),'bounded_sha256':hashlib.sha256(pd.util.hash_pandas_object(h,index=True).values.tobytes()).hexdigest()},
            'saved_context_read':{'path':str(SAVED),'filters':str(sf)},'saved_unitday_IRAO_literal_context':ctx,
            'phases':phases,'relevant_phase_details':details,
            'accepted_cross_window_phases':[p for p in phases if p['accepted_quality_gate'] and p['decision_window_crosses_known_units']],
            'inherited_boundary_phases':[p for p in phases if p['inherited_base_phase_carries_boundary']],
            'limits':'Quality admission before allocation; inherited phase alone is not evidence against new overlap. No F/H44, no new parameters/trials, no P&L counterfactual/returns/TR/Sharpe; financial source unchanged.',
            'new_trials':0,'portfolio_or_PnL_computed':False,'source_stat_before_after_exact':True}


def main():
    p=argparse.ArgumentParser();p.add_argument('--go',action='store_true');p.add_argument('--manifest-sha');a=p.parse_args()
    if not a.go:raise SystemExit('Await separate parent GO; no data read')
    if sha(HERE/'MANIFEST.json')!=a.manifest_sha:raise ValueError('Manifest mismatch')
    m=json.loads((HERE/'MANIFEST.json').read_text())
    for path,digest in m['frozen'].items():assert sha(path)==digest,('Frozen source/artifact changed',path)
    sys.dont_write_bytecode=True;output=HERE/'result.json'
    if output.exists():raise FileExistsError('Refuse silent rerun/overwrite')
    result=execute(m)
    for path,digest in m['frozen'].items():assert sha(path)==digest,('Frozen source/artifact changed after trace',path)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2,default=str)+'\n')


if __name__=='__main__':main()
