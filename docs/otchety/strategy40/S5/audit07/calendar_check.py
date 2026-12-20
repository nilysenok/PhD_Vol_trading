"""Cross-check the calendar before submission, executed prices and realized cash."""
from decimal import Decimal as D
from collections import Counter
import json

from audit06.aggregate import group,count,cash_rows
from audit07.groups import PARTS

LABELS='past own_e own_f core_e core_f flat_e week month coverage first six ban'.split()
HEIGHTS='U W T M WR TR MR J P'.split()
LEGS='gap pre_open hit next_bar last queue'.split()
DAYS='Q A B C AJ BY AR BR CR A2 B2 C2'.split()


def masks(raw,steps,n):
    assert set(steps)==set(range(len(LABELS))) and sum(raw.values())==n
    assert all(0<=key<4096 and m>0 for key,m in raw.items())
    live=n
    for bit,label in enumerate(LABELS):
        row=steps[bit]
        failures=sum(v for k,v in raw.items() if k>>bit&1)
        lost=sum(v for k,v in raw.items() if k and (k&-k)==1<<bit)
        live-=lost
        assert (row['cause'],row['total'],row['failures'],row['lost'],row['left'])==(label,n,failures,lost,live)
    assert live==raw.get(0,0)
    return live+raw.get(2048,0),raw.get(2048,0)


def calendar(t):
    totals={}
    w=group(t['windows'],'part ticker')
    prices=group(t['opportunity'],'book part')
    orders=group(t['funnel'],'book part')
    assert set(prices)=={(k,p) for k in DAYS for p in PARTS}
    assert set(orders)=={(s+k,p) for s in ('','E_') for k,p in prices}
    assert len(w)==34 and {q['part'] for q in t['barriers']}==set(PARTS)
    for p,n in [('R1',17731),('R2',13311)]:
        rows=[q for (part,paper),q in w.items() if part==p]
        assert len(rows)==17 and all(q['n']*17==n for q in rows)
        raw,steps={},{}
        for q in t['barriers']:
            if q['part']==p:
                if q['mask'] is None:
                    i=int(q['step'])
                    assert q['step']==i and i not in steps
                    steps[i]=q
                else:
                    k=int(q['mask'])
                    assert k==q['mask'] and k not in raw and q['step'] is None
                    raw[k]=q['n']
        ready,banned=masks(raw,steps,n)
        assert count(rows,'ban')==steps[11]['failures']
        counts=Counter()
        for v in t['gap']:
            if v['part']==p:
                counts[v['key']]+=v['n']
        fields={k+'_'+level for k in ('time','high','low','close') for level in HEIGHTS}
        fields.update('change_A change_B change_C A B C CR BR_B2 abc'.split())
        assert all(counts[k]==ready for k in fields) and set(counts)<=fields
        assert sum(v['n'] for v in t['gap'] if v['part']==p and v['key']=='abc'
                   and json.loads(v['value'])[-1])==banned
        totals[p]=(n,ready,banned)
        for k in DAYS:
            q=prices[k,p]
            assert q['n']==n and q['tickers']==17 and q['dates']*17==n and q['permitted']<=ready-banned
            for s in ('','E_'):
                o=orders[s+k,p]
                assert o['total']==n and o['ready']==ready
                assert o['price']<=ready and o['price']-o['ban6']==o['rights']==q['permitted']
                assert o['rights']==o['blocked']+o['submitted'] and o['bought']==o['sold']+o['censored']
                assert o['submitted']==o['bought']+o['ban8']+o['expired']+o['pending']
    return totals


def shapes(t,same,totals):
    rows=group(t['shapes'],'book part side stage')
    assert len(rows)==640
    group(t['stages'],'book part cause')
    for q in t['support']:
        a,p=q['book'],q['part']
        losses={r['cause']:r['n'] for r in t['stages'] if (r['book'],r['part'])==(a,p)}
        n,ready,banned=totals[p]
        assert sum(losses.values())==n and losses.get('SAMPLE',0)==q['raw0_n']+q['raw1_n']
        assert losses.get('INPUT',0)==n-ready and losses.get('BAN6',0)==banned
        for i in (0,1):
            for stage in ('before','kept','lost','weighted'):
                z=rows[a,p,i,stage]
                for field in [*LEGS,'net','before','closing','same_o','same_p','wait_minutes','hit_minutes']:
                    assert (z[field] is None)==(z['n']==0)
                    same(z[field+'_mass'],z['mass'])
                if z['n']:
                    same(z['before'],sum(z[k] for k in LEGS))
                    same(z['wait_minutes'],10)
                    same(z['hit_minutes'],10*(6-z['j']))
                for field in ('holding','hold_minutes','missed','after_noon','noon','r_move','from_r'):
                    assert (z[field] is None)==(z[field+'_mass']==0)
                    assert 0<=z[field+'_mass']<=z['mass']+D('2e-12')


def chronology(paths,times,same):
    assert count(paths)==count(times)
    for r in paths:
        for field in [*LEGS,'closing','before','net','positive','holding']:
            n=0 if field=='holding' and r['sale']=='RIGHT_EDGE' else r['n']
            assert n==r[field+'_n'] and (r[field+'_sum'] is None)==(n==0)
        same(r['before_sum'],sum(r[k+'_sum'] for k in LEGS))
        assert (r['early']==0 or r['early']==1)
    for r in times:
        for k,same_price,lag in [('at_start','same_o','opening_minutes'),('at_core','same_p','prev_minutes')]:
            assert r[lag+'_n']==r['n'] and bool(r[k])==(r[lag+'_sum']==0)
            assert not r[k] or r[same_price]
        assert r['wait_minutes_n']==r['n'] and r['wait_minutes_sum']==10*r['n']
        assert r['hold_minutes_n']==r['missed_n']
    assert count(paths,'holding_n')==count(times,'hold_minutes_n')
    assert count([r for r in paths if r['early']])==count([r for r in times if not r['at_start']])


def outcomes(t,same,s,clock):
    totals=calendar(t)
    shapes(t,same,totals)
    opportunities=group(t['opportunity'],'book part')
    for (name,p),q in clock.items():
        if name=='REF118':
            continue
        def get(table):
            return [r for r in t[table] if (r['book'],r['part'])==(name,p)]
        ledger,reserves,fills=map(get,('delay','reserve','components'))
        cash_rows(ledger,reserves,fills)
        assert count(fills)==q['n']==count(get('rights'),'fills')==count(get('funds'))
        assert count(ledger)==count(get('rights'))
        assert count([x for x in get('funds') if x['buy']])==count(reserves,'strict')
        for field,target in [('net','entry_net'),('removed','entry_out'),('k','k')]:
            same(count(fills,field),q[target])
        for item in fills:
            same(item['net']+item['fee'],item['gross'])
            same(item['net']-item['removed'],item['k'])
        buys=[r for r in fills if r['kind']=='DAY']
        day=name.removeprefix('E_')
        assert count([r for r in ledger if r['kind']=='DAY'])==(
            0 if day=='REF' else opportunities[day,p]['permitted'])
        paths,times=get('path'),get('timing')
        assert count(paths)==count(buys)
        chronology(paths,times,same)
        same(count(paths,'net_sum')/D(17),count(buys,'net'))
    tail=group(t['tail'],'book top')
    for q in t['differences']:
        if q['part']!='R':
            continue
        a,b=q['a'],q['b']
        moves=[r for r in t['moves'] if (r['a'],r['b'])==(a,b)]
        for pct in (1,5,10):
            for key,side in zip((a,b),'ab'):
                assert count(moves,f'out_{side}_{pct}')==tail[key,pct]['n']
            same(sum(f[f'out_unique_{pct}']+f[f'out_common_{pct}'] for f in moves),
                 tail[a,pct]['removed']-tail[b,pct]['removed'])
