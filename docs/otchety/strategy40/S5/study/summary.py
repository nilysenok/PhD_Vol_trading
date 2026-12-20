"""Descriptive reductions. No strategy, order or calendar changes."""
from itertools import combinations
from math import fsum,isfinite
import pandas as pd
import numpy as np
from study.money import DAY,SESSION,TRADE_FIELDS
from candidate.numbers import near,require
from candidate.storage import NAMES,BASE
from r05_adapter import PAPERS

PART = ('R','R1','R2')
METRICS = dict(sh='sharpe_ew',annual='dohodnost_pct',dd='prosadka_pct',
               days='dolya_pribylnyh_dnej_pct',measure='mera',w5='without_best5',
               exposure='ekspoziciya_pct',trades='vhodov',removed='removed_best5')
TARGET = {'sh':1.28,'annual':1.8,'dd':-1.9,'days':57.8}


def metrics(score,ctrl):
    result = {k:score[v] for k,v in METRICS.items()}
    y = {int(k):v for k,v in score['years'].items()}
    require(set(y)==set(range(2015,2022)) and all(isfinite(x) for x in y.values()),'years')
    flags = dict(sh=result['sh']>=1.5,positive=min(y.values())>0,w5=result['w5']>=.7,
                 dd=result['dd']>=ctrl['prosadka_pct'],measure=result['measure']<=ctrl['mera'])
    result.update({'gate_'+k:int(v) for k,v in flags.items()})
    result.update({'target_'+k:int(result[k]>=v) for k,v in TARGET.items()})
    result.update({'sh_'+str(k):v for k,v in y.items()})
    return result


def front(rows):
    df = pd.DataFrame(rows).set_index('book')
    for mask,name in ((df.index.str.startswith('E_'),'combined'),
                      (~df.index.str.startswith('E_') & (df.index!=BASE),'day')):
        values = df.loc[mask,list(TARGET)]
        for row in values.index:
            a = values.loc[row]
            other = values.drop(row)
            above = other[((other>=a).all(axis=1)&(other>a).any(axis=1))]
            df.loc[row,'family'] = name
            df.loc[row,'dominated'] = len(above)
            df.loc[row,'superior'] = ','.join(above.index)
    return df.reset_index()


def draw(series,sync):
    a = series.cumsum()
    distance = a-a.cummax()
    end = distance.idxmin()
    if distance.at[end]==0:
        return dict(t='EW',peak=None,bottom=None,recovery=None,dd=0.,sync=0.,other=0.)
    peak = a.loc[:end].idxmax()
    recovery = a.index[(a.index>end)&(a>=a.loc[peak])]
    choose = (a.index>peak)&(a.index<=end)
    return dict(t='EW',peak=peak,bottom=end,recovery=None if not len(recovery) else recovery[0],
                dd=distance.at[end],sync=fsum(series[choose&sync]),other=fsum(series[choose&~sync]))


def summaries(book,d,h,t,j,terms,tables,score):
    d['year'] = d.d.str[:4]
    d['quarter'] = d.year+'Q'+((d.d.str[5:7].astype(int)+2)//3).astype(str)
    d['month'] = d.d.str[:7]
    d['part'] = np.where(d.year<'2019','R1','R2')
    d['losses'] = d.net.lt(0).groupby(d.d).transform('sum')
    d['sync'] = (d.losses>=3).astype(int)
    d['active'] = d.exp.gt(0).astype(int)
    d['loss'] = d.net.clip(upper=0.)
    d['profit'] = d.net.clip(lower=0.)
    d['total'] = 'R'
    cash = [*DAY,'loss','profit']
    counts = ['present','buy','sell','active']
    groups = []
    for group in ('total','part','year','quarter','month','t','regime','vol','liq','losses','sync'):
        by = d.groupby(group,sort=True)
        a = by[cash+counts].sum()
        a[cash] /= 17
        a['observations'] = by.size()
        a['dates'] = by.d.nunique()
        a['group'] = group
        a['label'] = a.index.astype(str)
        groups.append(a)
    out = {'slices':pd.concat(groups,ignore_index=True)}
    out['hours'] = (h/17).rename_axis('hour').reset_index()
    out['ticker_year'] = (d.groupby(['year','t'])[cash+counts].sum()).reset_index()
    out['ticker_year'][cash] /= 17
    port = d.groupby('d')[list(DAY)].sum()/17
    port['active'] = d.groupby('d').active.max().astype(bool)
    port['sync'] = d.groupby('d').sync.max().astype(bool)
    high = draw(port.net,port.sync)
    near(high['dd'],high['sync']+high['other'])
    out['dd'] = pd.concat([j.drop(columns='i'),pd.DataFrame([high])],ignore_index=True)
    near(fsum(j.dd)*100/17,score['prosadka_pct'])
    out['loss_pairs'] = loss_pairs(d)
    out['trades'],out['tail'] = distributions(t,tables)
    out['clock'] = clocks(tables,t,terms,port)
    if book!=BASE:
        out['rights'],out['funds'] = rights(tables)
    return out,port


def rights(tables):
    q = tables['requests'].copy()
    q['part'] = np.where(pd.to_datetime(q.known)<pd.Timestamp('2019-01-01'),'R1','R2')
    q['acted'] = q.entry.notna()
    rows = q.groupby(['part','night','result']).agg(n=('ticker','size'),fills=('acted','sum'),
        dates=('known',lambda x:x.dt.normalize().nunique()),tickers=('ticker','nunique')).reset_index()
    cash = tables['cash'].copy()
    require(len(cash)==int(q.acted.sum()),'cash keys')
    cash['part'] = np.where(cash.vhod<pd.Timestamp('2019-01-01'),'R1','R2')
    cash['date'] = cash.vhod.dt.normalize()
    funds = cash.groupby(['part','buy']).agg(n=('ticker','size'),dates=('date','nunique'),
         tickers=('ticker','nunique'),zero=('sign_after',lambda s:int((s==0).sum())),
         largest_deficit=('deficit','max'),min_balance=('after','min')).reset_index()
    return rows,funds


def loss_pairs(d):
    wide = d.pivot(index='d',columns='t',values='net')
    result = []
    for x,y in combinations(PAPERS,2):
        hit = (wide[x]<0)&(wide[y]<0)
        result.append((x,y,int(hit.sum()),fsum((wide[x]+wide[y])[hit])/17))
    return pd.DataFrame(result,columns=['left','right','dates','pair_loss'])


def clocks(tables,t,terms,port):
    selected = tables['best5_selected']
    reduced = tables['best5_reduced_days']
    values = []
    first = pd.Timestamp('2019-01-01')
    for n,part in enumerate(('R1','R2')):
        seg = port.loc[(port.index>='2019')==bool(n)]
        entered = t.loc[(t.entry>=first)==bool(n)]
        rank = selected.loc[(selected.vhod>=first)==bool(n)]
        deducted = selected.loc[(selected.deduction_day>=first)==bool(n)]
        left = reduced.loc[(reduced.den>=first)==bool(n)]
        full = fsum(seg.net)
        paid = fsum(entered.net)/17
        k = paid-fsum(rank.rezultat)/17
        w = fsum(left.net)/17
        near(k,terms['k'][n])
        near(w,full-fsum(deducted.rezultat)/17)
        near(fsum(seg['xs']),terms['flow'][n]['x'])
        near(full,terms['flow'][n]['net'])
        values.append(dict(part=part,net=full,x=fsum(seg['xs']),entry_net=paid,k=k,reduced=w,
            fee=fsum(seg.fee),funding=fsum(seg.rf),n=len(entered),removed=len(rank),
            deducted=len(deducted),entry_out=fsum(rank.rezultat)/17,
            financial_out=fsum(deducted.rezultat)/17,censored=int(entered.exit.isna().sum()),
            rollover=int((entered.exit>=first).sum()) if n==0 else 0,
            carry_net=paid-full,forced=fsum(seg.forced),open_day=fsum(seg.open_day),
            clean=fsum(seg.net)-fsum(seg.forced)-fsum(seg.open_day)))
    near(fsum(q['k']-q['reduced'] for q in values),0.)
    require(sum(q['rollover'] for q in values)<=terms['cross'] and
            sum(q['removed'] for q in values)==terms['removed'],'clock reconciliation')
    return pd.DataFrame(values)


def distributions(t,tables):
    quant = []
    def add(group,key,f):
        record = dict(group=group,label=key,n=len(f),sum_net=fsum(f.net)/17)
        if len(f):
            record.update(dates=f.entry.dt.normalize().nunique(),papers=f.t.nunique(),
                          winners=int((f.net>0).sum()),overnight=int((f.nights>0).sum()))
            for col in ('net','bars','nights','lo','hi','lc','hc','one','three','six','evening','first'):
                a = f[col].dropna().to_numpy(float)
                record[col+'_n'] = len(a)
                if len(a):
                    p = (.01,.05,.25,.5,.75,.95,.99) if col=='net' else (.05,.5,.95)
                    for prob,z in zip(p,np.quantile(a,p)):
                        record[col+'_p'+str(round(prob*100))] = z
        quant.append(record)
    add('all','R',t)
    for col in ('status','night','width'):
        for k,f in t.groupby(col):
            add(col,str(k),f)
    ordered = t.sort_values(['net','entry','t'],ascending=[False,True,True])
    mass = fsum(t.net[t.net>0])/17
    tail = []
    for p in (1,5,10):
        n = min(len(t),max(1,round(len(t)*(p/100))))
        a = ordered.iloc[:n]
        if p==5:
            require(list(zip(a.t,a.entry))==[(r.ticker,r.vhod)
                    for r in tables['best5_selected'].itertuples()],'rank ties')
        amount = fsum(a.net)/17
        tail.append(dict(top=p,n=n,removed=amount,left=fsum(ordered.net.iloc[n:])/17,
                         mass=mass,share=amount/mass if mass>0 else None))
    return pd.DataFrame(quant),pd.DataFrame(tail)


def stack(tables):
    # Preserve the union of columns, including a completely empty control.
    cols = list(dict.fromkeys(k for df in tables for k in df.columns))
    return pd.DataFrame.from_records([x for df in tables for x in df.to_dict('records')],columns=cols)
