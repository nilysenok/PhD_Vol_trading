"""Independent aggregates for saved opening121 only; no strategy/market execution.
Run from the trend worktree: python3 docs/plany/trend/proverki/proverka121_metrics.py /tmp/metrics121.json
No production metric helpers are imported. Scalar rounding is reproduced explicitly.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
CEL = ROOT/'docs/plany/trend/cel'
START, END = pd.Timestamp('2022-01-03'), pd.Timestamp('2026-02-03')
YEARS = 4+34/365
TARGET = {'S3': (.62,16.4,-34.9,51.6), 'S4': (.92,14.8,-28.,52.2)}


def load_rate():
    # Bounded streaming of the already extracted dissertation rate, no price inputs.
    rows=[]
    with (ROOT/'docs/plany/trend/a_itog/stavka_dissertacii.csv').open() as f:
        for r in csv.DictReader(f):
            if START <= pd.Timestamp(r['date']) <= END:
                rows.append((pd.Timestamp(r['date']),float(r['stavka_annual'])))
    return pd.Series(dict(rows)).sort_index()


def shortfalls(strat, sh, ret, dd, wr):
    a,b,c,d=TARGET[strat]
    return {'sharpe':max(0.,(a-sh)/a),'return':max(0.,(b-ret)/b),
            'drawdown':max(0.,(abs(dd)-abs(c))/abs(c)), 'win_share':max(0.,(d-wr)/d)}


def evaluate(q, rate, strat):
    assert q.date.min()>=START and q.date.max()<=END
    dates=pd.DatetimeIndex(sorted(q.date.unique()))
    by=q.groupby('ticker',sort=True); tickers=sorted(q.ticker.unique())
    assert len(tickers)==17
    per=[]; net_wide=pd.DataFrame(0.,index=dates,columns=tickers)
    expo_wide=net_wide.copy()
    for t,g in by:
        g=g.sort_values('date'); p=g.pos.values; net=(g.g_close-g.cost).values
        live=abs(p)>0; n=len(g); scale=float(g.scale.iloc[0]) if 'scale' in g else 1.
        cum=np.cumsum(net/scale)
        dd=round(float(np.max(np.maximum.accumulate(cum)-cum))*100,2)
        wr=100*float(np.mean(net[live]>0)) if live.any() else 0.
        net_wide.loc[g.date,t]=net; expo_wide.loc[g.date,t]=abs(p)
        per.append({'ticker':t,'sessions':n,'active_days':int(live.sum()),'profit_days':int(((net>0)&live).sum()),
                    'win_share_exact':wr,'win_share_rounded':round(wr,1),
                    'return_calendar_rounded':round(float(sum(net))*100/YEARS,2),
                    'return_252_rounded':round(float(sum(net))*100/(n/252),2),
                    'return_period':float(sum(net))*100,'drawdown_rounded':-dd,
                    'exposure_rounded':round(float(np.mean(abs(p)))*100,1),
                    'trades_calendar_rounded':round(float(g.entries.values[1:].sum())/YEARS,1),
                    'scale':scale})
    active=[p for p in per if p['active_days']>0]
    mean=lambda key,rows=per:float(np.mean([p[key] for p in rows]))
    nr=net_wide.sum(axis=1).values/17; exposure=expo_wide.sum(axis=1).values/17
    cd=np.r_[1.,np.diff(dates.values).astype('timedelta64[D]').astype(float)]
    # Exact old convention: reindex on session dates THEN forward/backward fill.
    kra=rate.reindex(dates).ffill().bfill().values; rf=kra/365
    total=nr+np.maximum(0.,1-exposure)*rf*cd-np.maximum(0.,exposure-1)*(kra+.02)/365
    excess=total-rf*cd
    sh_exact=float(excess.mean()*np.sqrt(252)/np.std(total,ddof=1)); sh=round(sh_exact,3)
    out={'per_ticker':per,'n_tickers':len(per),'n_active_tickers':len(active),
         'inactive_tickers':[p['ticker'] for p in per if not p['active_days']],
         'n_sessions':len(dates),'years':YEARS,'sharpe_exact':sh_exact,'sharpe':sh,
         'sharpe_calendar':round(sh*np.sqrt(len(dates)/YEARS/252),3),
         'return_calendar':mean('return_calendar_rounded'),'return_252':mean('return_252_rounded'),
         'return_period':mean('return_period'),'drawdown_mean17':mean('drawdown_rounded'),
         'exposure_mean17':mean('exposure_rounded'),'trades_calendar':mean('trades_calendar_rounded'),
         'win_mean17':mean('win_share_rounded'),'win_mean_active':mean('win_share_rounded',active),
         'win_mean17_exact':mean('win_share_exact'),'win_mean_active_exact':mean('win_share_exact',active),
         'rate_source_first':str(rate.index.min().date()),'rate_source_last':str(rate.index.max().date()),
         'rate_at_first':float(kra[0]),'rate_at_last':float(kra[-1]),
         'rate_sessions_missing_before_fill':int(rate.reindex(dates).isna().sum())}
    out['win_pooled']=100*sum(p['profit_days'] for p in per)/sum(p['active_days'] for p in per)
    for label, wr in [('mean17',out['win_mean17']),('active',out['win_mean_active'])]:
        lags=shortfalls(strat,sh,out['return_calendar'],out['drawdown_mean17'],wr)
        out['shortfalls_'+label]=lags;out['measure_'+label]=max(lags.values())
    return out


def main(output):
    with (CEL/'vorota.csv').open() as f:
        r=next(r for r in csv.DictReader(f) if int(r['num'])==121)
    rate=load_rate(); result={'opening':121,'period':[str(START.date()),str(END.date())]}
    for strat in ('S3','S4'):
        name=r[strat.lower()]; path=CEL/'vorota'/'121'/(name+'.parquet')
        q=pd.read_parquet(path,filters=[('date','>=',START),('date','<',END+pd.Timedelta(days=1))])
        q['date']=pd.to_datetime(q.date)
        result[strat]=evaluate(q,rate,strat);result[strat]['name']=name
        result[strat]['recorded_raw']={k:float(r[strat+'_'+k]) for k in ('sharpe','ret','dd','wr','expo')}
    result['pair_measure_mean17']=max(result[s]['measure_mean17'] for s in ('S3','S4'))
    result['pair_measure_active']=max(result[s]['measure_active'] for s in ('S3','S4'))
    Path(output).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({s:{k:v for k,v in result[s].items() if k!='per_ticker'} for s in ('S3','S4')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else '/tmp/metrics121.json')
