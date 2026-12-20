"""Independent S2 diagnostics. Only registered base ledgers, day labels and rates."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from audit_reversal import HERE, registry, trace, ledger, require, signed

MASK=HERE.parents[3]/'PhD_Vol_trading_gl3v_kontr/moex_volatility/kontr/out/pravila/razrabotka/bars_10m.parquet'
PIN='9cba675ea83bcf09ad66d88ab351cf2f626616f817516092cb5b8a099e4bf2bb'
NAMES='AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
CAP=10**9  # kopecks
YEAR=2471/365.25
OUTPUT=HERE/'science/S2'


def mask(days):
    import pandas as pd
    import pyarrow.parquet as pq
    # Only the physical development file. Read no quotes and no volumes.
    data=pq.read_table(BytesIO(signed(MASK,PIN)),columns=['ticker','datetime','sessiya'],
                       filters=[('datetime','>=',datetime(2015,3,27)),
                                ('datetime','<',datetime(2021,12,31))]).to_pandas()
    time=data.datetime
    require(time.min()>=datetime(2015,3,27) and time.max()<datetime(2021,12,31),'bounds')
    minute=time.dt.hour*60+time.dt.minute
    d=pd.Index(days).get_indexer(time.dt.normalize())
    j=pd.Index(NAMES).get_indexer(data.ticker)
    use=(data.sessiya=='osnovnaya') & (d>=0) & minute.between(590,1120)
    require(min(j)>=0 and minute[use].mod(10).eq(0).all(),'labels')
    grid=np.zeros((len(days),17,54),bool)
    grid[d[use],j[use],(minute[use]-590)//10]=True
    require(grid.sum()==use.sum() and grid.any(axis=2).all(),'sparse grid')
    return grid


def chunks(label,n,parts,b):
    if (n,label) in ((60,'C'),(96,'B'),(99,'C'),(109,'C'),(116,'C')):
        return [parts['first'],parts['second']]
    return [v for k,v in sorted(parts.items()) if k.startswith(label) and k[1:].isdigit()] or [b]


def occupancy(legs,grid,count):
    """Sum per-fill cash times the observed fraction of each session."""
    exp=np.zeros(len(grid))
    spans=[]
    for leg in legs:
        b=leg[leg['q']>0]
        if not len(b):
            continue
        d=b['day'].astype(int)
        j=b['j'].astype(int)
        end=b['sell'].astype(int)
        step=end//54
        require(np.all((end>b['buy']) & (step<=10) & (d+step<len(grid))),'duration')
        debit=b['debit'].astype(float)/(CAP//17)/17
        cut=np.zeros(len(d))
        early=np.full(len(d),-1)
        if 'partial' in b.dtype.names:
            use=b['partial']>0
            early[use]=b['early'][use]
            cut[use]=b['partial'][use]/b['q'][use]
        if 'trim_q' in b.dtype.names:
            use=b['trim_q']>0
            require(not np.any(cut[use]),'two early sales')
            early[use]=b['trim_sell'][use]
            cut[use]=b['trim_q'][use]/b['q'][use]
        for offset in range(int(step.max())+1):
            ix=np.flatnonzero(step>=offset)
            k=d[ix]+offset
            t=j[ix]
            if offset==0:
                used=b['bars'][ix].astype(float)
            elif 'future_bars' in b.dtype.names:
                used=b['future_bars'][ix,offset-1].astype(float)
            else:
                used=b['next_bars'][ix].astype(float)
            sold=(early[ix]>=0)&(early[ix]//54==offset)
            after=(early[ix]>=0)&(early[ix]//54<offset)
            if sold.any():
                z=ix[sold]
                if not offset:
                    lost=(grid[k[sold],t[sold]] & (np.arange(54)>=early[z,None])
                          & (np.arange(54)<end[z,None])).sum(1)
                    used[sold]-=lost*cut[z]
                else:
                    used[sold]*=1-cut[z]*(1-b['trim_bars'][z]/count[k[sold],t[sold]])
            used[after]*=1-cut[ix[after]]
            require(np.all((used>=0)&(used<=count[k,t])),'cash time')
            np.add.at(exp,k,debit[ix]*used/count[k,t])
        direction=b['side'] if 'side' in b.dtype.names else np.ones(len(d),int)
        spans.extend(zip(j,d*54+b['buy'],d*54+end,direction,
                         np.where(early>=0,d*54+early,-1)))
    return exp, np.asarray(sorted(spans),dtype='<i8').reshape(-1,5)


def measures(net,active,rf,exp):
    pn=net.sum(1)/CAP
    total=pn+(1-exp)*rf
    deviation=np.std(total,ddof=1)*np.sqrt(len(pn)/YEAR)
    excess=pn.sum()-(exp*rf).sum()
    c=net.cumsum(0)
    dd=(np.maximum.accumulate(c,axis=0)-c).max(0).sum()
    return dict(annual_pct=100*pn.sum()/YEAR,drawdown_pct=100*dd/CAP,
                positive_pct=100*np.mean((net>0).sum(0)/active.sum(0).clip(min=1)),
                sharpe=excess/YEAR/deviation if deviation else 0,
                free_annual_pct=(rf*(1-exp)).sum()*100/YEAR,
                exposure_pct=exp.mean()*100,vol=deviation*100)


def frontier(rows):
    a=np.array([[r['annual_pct'],-r['drawdown_pct'],r['sharpe'],r['positive_pct']] for r in rows])
    require(np.isfinite(a).all(),'front')
    return [r['id'] for r,q in zip(rows,a)
            if not np.any((a>=q).all(axis=1)&(a>q).any(axis=1))]


def summarize(rows):
    dd=[r for r in rows if r['drawdown_pct']<=4.8]
    def best(k,items=rows):
        w=max(items,key=lambda r:r[k])
        return [w['id'],w[k]]
    return dict(count=len(rows),powered=sum(r['powered'] for r in rows),
                unique_cash=len({r['cash'] for r in rows}),unique_times=len({r['times'] for r in rows}),
                sharpe=best('sharpe'),annual=best('annual_pct'),gross=best('gross_pct'),
                positive=best('positive_pct'),ratio=best('ratio',[r for r in rows if r['ratio'] is not None]),
                dd_count=len(dd),dd_annual=best('annual_pct',dd),dd_sharpe=best('sharpe',dd),
                limits=frontier(rows),covered_limits=frontier([r for r in rows if r['powered']]))


def unpack(raw):
    with np.load(BytesIO(raw),allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def audit(last,emit):
    ref=rf=grid=None
    rows=[]
    for n,row,journal,folder in registry(last):
        root,pins=trace(row,journal,folder)
        inputs=['summary.json','base.npz','signals.npz']
        if 'base_parts.npz' in pins:
            inputs.append('base_parts.npz')
        def read(k):
            return signed(root/k,pins[k])
        result=json.loads(read('summary.json'))
        require(result['number']==n and row['decision']==result['decision'],n)
        base=result['scenarios']['base']
        with np.load(BytesIO(read('signals.npz')),allow_pickle=False) as src:
            days=src['days'].astype('datetime64[D]')
            rates=src['rf']
        if grid is None:
            require(len(days)==1709 and np.all(days[1:]>days[:-1]) and str(days[0])=='2015-03-27'
                    and str(days[-1])=='2021-12-30' and rates.shape==days.shape,'calendar')
            ref=days
            rf=rates
            grid=mask(days)
            count=grid.sum(2)
            emit('CALENDAR',dates=len(days),marks=int(count.sum()),low=int(count.min()),
                 high=int(count.max()),rate=float(rf.sum()/YEAR*100))
        require(np.array_equal(days,ref) and np.array_equal(rf,rates),'same series')
        books=unpack(read('base.npz'))
        parts=unpack(read('base_parts.npz')) if len(inputs)==4 else {}
        for tag in 'ABC':
            key=str(n)+tag
            b=books[tag]
            net,active=ledger(b,len(ref))
            legs=chunks(tag,n,parts,b)
            exp,span=occupancy(legs,grid,count)
            observed=measures(net,active,rf,exp)
            saved=base['arms'][tag]
            diff={k:float(abs(v-saved[k])) for k,v in observed.items() if k!='vol'}
            require(max(diff.values())<1.e-9,(key,diff))
            sums={k:int(b[k].sum()) for k in ('gross','net','fee','debit')}
            require(all(round(100*saved[k])==sums[k] for k in ('gross','net','fee')) and
                    int(net.sum())==sums['net'] and
                    sum(int(s['debit'].sum()) for s in legs)==sums['debit'],(key,'money'))
            ratio=observed['annual_pct']/observed['drawdown_pct'] if observed['drawdown_pct']>0 else None
            require(ratio is not None or sums['net']<=0,(key,'unbounded ratio'))
            p=base['tests'][tag]
            rows.append(dict(id=key,powered=bool(p['powered']),deviation=max(diff.values()),
                        trades=len(span),openings=int((b['q']>0).sum()),ratio=ratio,**observed,**sums,
                        gross_pct=100*sums['gross']/CAP/YEAR,first=int(net[days<np.datetime64('2019-01-01')].sum()),
                        raw=float(p['blocks']['21']['p']) if p['powered'] else 1.,
                        cash=sha256(net.astype('<i8').tobytes()).hexdigest(),
                        times=sha256(span.tobytes()).hexdigest()))
        emit('ROUND',number=n,pins={k:pins[k] for k in inputs},arms=rows[-3:])
        if n==377 or n==last:
            emit('FRONT',last=n,**summarize(rows))
    emit('PASS',calls=0,rows=len(rows),deviation=max(r['deviation'] for r in rows))


def run(last,target):
    require(377<=last and re.fullmatch('feasible'+str(last)+'_[0-9]{2}[.]jsonl',target),'scope')
    with (OUTPUT/target).open('x') as out:
        def emit(event,**values):
            print(json.dumps(dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**values),
                             sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',calls=0,mask=PIN,columns=['ticker','datetime','sessiya'],last=last,
             code={p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),HERE/'audit_reversal.py')})
        try:
            audit(last,emit)
        except BaseException as e:
            emit('ERROR',detail=str(e)[:360])
            raise


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
