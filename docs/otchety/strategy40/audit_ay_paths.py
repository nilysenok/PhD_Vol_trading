"""Audit only observed marks between already confirmed AY06 entries and exits."""
from collections import Counter
import math
from audit_legs import (OUTPUT, FILES, signed, sha256, market, payments, stock, require, HERE, Path,
                        json, datetime, timezone, os, re, sys, np)

PRIOR='f7921b80da72ffb2bd6454b9a5490a59158c81c12d37e2683a62950e6e8b3b05'
RUB=1.e7/17
MEASURES='pre_f pre_e post_f post_e gross fee net div_first div_after'.split()


def summarize(orders):
    total={k:float(math.fsum(o[k] for o in orders)*RUB) for k in MEASURES}
    for l in ('f','e'):
        total['residual_'+l]=total['post_'+l]-total['fee']
        total['positive_'+l]=sum(o['post_'+l]>o['fee'] for o in orders)
    return dict(n=len(orders),**total)


def reconcile(ticker,frame,days_buys,days_sales,net,ledger,orders):
    morning=frame[frame.sessiya=='osnovnaya']
    groups={str(d.date()):g for d,g in morning.groupby(morning.datetime.dt.normalize())}
    cal=sorted(groups)
    require([o['sell'] for o in orders]==days_sales and [o['buy'] for o in orders]==days_buys,'keys')
    for o in orders:
        i,j=(cal.index(o[k]) for k in ('buy','sell'))
        require(ticker==o['ticker'] and j-i==o['nights'] and cal[i+1]==o['next']
                and 0<j-i<=5 and o['buy_lag']>0 and o['fee']==.001,'terms')
        start=groups[cal[i]].close.iloc[-1]
        end=groups[cal[j]].close.iloc[-1]
        # Independent factorization of prepaid and subsequent legs.
        d=ledger.get(cal[i+1],0.)
        tail=math.prod(1+ledger.get(cal[q],0.)/groups[cal[q-1]].close.iloc[-1] for q in range(i+2,j+1))
        require(abs(o['div_first']-math.log1p(d/start))+abs(o['div_after']-math.log(tail))<1e-12,'income')
        for s,b in enumerate(('f','e')):
            a=groups[cal[i+1]].iloc[s]
            require(a.datetime.hour*60+a.datetime.minute==o[b] and a.open>0,'mark')
            p=math.log((a.open/start)*(1+d/start))
            q=math.log(end/a.open*tail)
            require(abs(o['pre_'+b]-p)+abs(o['post_'+b]-q)+abs(o['net']-(p+q-o['fee']))<1e-12,'parts')
    require(abs(summarize(orders)['net']-net)<1e-6,'ticker net')


def benefits(dates,events):
    # First observation *strictly* after the ex-rights reference date.
    from bisect import bisect
    out=Counter()
    for date,amount in events:
        k=bisect(dates,date)
        if 0<k<len(dates):
            out[dates[k]]+=amount
    return out


def audit(emit):
    from science.S2.ay_independent import ay06
    from science.S2.gap_ay import split_ay
    previous=list(map(json.loads,signed(OUTPUT/'legs_02.jsonl',PRIOR).splitlines()))
    require(previous[-1]['event']=='PASS','prior')
    proof,=[x for x in previous if x['event']=='COMPARE']
    names={'bars_10m.parquet','indeks_10m.parquet','s2_events.csv','ay_independent.py'}
    raw={p.name:signed(p,pin) for p,pin in FILES.items() if p.name in names}
    panel=market(raw['bars_10m.parquet'])
    index=market(raw['indeks_10m.parquet'],True)
    events=payments(raw['s2_events.csv'])
    emit('PINS',names=len(panel))
    orders=[]
    for k,f in sorted(panel.items()):
        a=ay06(k,stock(f),stock(index),events[k])
        rows=split_ay(k,f,index,events[k])
        dates=lambda field:list(map(str,a['days'][a[field]]))
        ledger=benefits(list(map(str,a['days'])),events[k])
        require(len(rows)==proof['names'][k]['n'],'entry count')
        reconcile(k,f,dates('buy'),dates('sell'),proof['names'][k]['net'],ledger,rows)
        orders+=rows
    require(len(orders)==43 and Counter(str(o['buy_lag']) for o in orders)==proof['minutes']['buy'],'timing')
    groups={'all':orders,'first':[r for r in orders if r['buy']<'2019'],'late':[r for r in orders if r['buy']>='2019'],
            'early_exit':[r for r in orders if not r['due']],'due':[r for r in orders if r['due']],
            'cross':[r for r in orders if r['cross']],'dividend':[r for r in orders if r['div_first']+r['div_after']>0],
            'on_time':[r for r in orders if r['f']==590],'later':[r for r in orders if r['f']>590]}
    emit('PARTS',groups={k:summarize(v) for k,v in groups.items()},
         by_name={k:summarize([r for r in orders if r['ticker']==k]) for k in panel},
         by_year={y:summarize([r for r in orders if r['buy'][:4]==str(y)]) for y in range(2015,2022)},
         counts=dict(nights=Counter(int(o['nights']) for o in orders),open=Counter(o['f'] for o in orders),
                     boundary=sum(o['buy'][:4]!=o['sell'][:4] for o in orders)))


def run(target):
    require(re.fullmatch(r'ay_path_[0-9]{2}\.jsonl',target),'name')
    codes=[Path(__file__),OUTPUT/'gap_ay.py',OUTPUT/'ay_independent.py',HERE/'audit_legs.py',
           HERE/'audit_feasible377.py',HERE/'audit_reversal.py']
    with (OUTPUT/target).open('x') as out:
        def emit(event,**fields):
            row=dict(event=event,utc=datetime.now(timezone.utc).isoformat(),candidates=0,**fields)
            print(json.dumps(row,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',code={p.name:sha256(p.read_bytes()).hexdigest() for p in codes},prior=PRIOR,
             pins={p.name:v for p,v in FILES.items() if p.suffix in ('.csv','.parquet')})
        try:
            audit(emit)
        except BaseException as e:
            emit('STOP',message=str(e)[:120],kind=type(e).__name__)
            raise
        emit('PASS')


if __name__=='__main__':
    run(sys.argv[1])
