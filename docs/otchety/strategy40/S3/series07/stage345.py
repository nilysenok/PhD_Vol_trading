"""Persist the single pre-declared A timing contrast, never modify decisions."""
from unittest.mock import patch
import json
import sys
import numpy as np
import stage330 as core
from stage330 import a,old,screen7
from flow7 import digest

LABEL='A_main_signal_to_reentry'


def method(n,attempt):
    plan=core.method(n,attempt)
    if n==345:
        plan['previews'].append(LABEL)
        assert len(plan['previews'])==28
    return plan


def records(d,base,z,dates):
    mo=d['hour_o'].reshape(-1,17)
    price=d['hour_c'].reshape(-1,17)
    k=d['hour_k'].reshape(-1,17)
    fills=z['fills']
    rows=[]
    for t,j in zip(*np.where(z['reasons']==3)):
        cut=t*9
        assert z['team'][t,j] and not z['team'][t-1,j]
        sold=np.flatnonzero(fills[:cut,j]<0)[-1]
        buy=np.flatnonzero(fills[:sold,j]>0)[-1]
        mark=mo[buy,j].round(12)
        seq=price[sold:cut,j].round(12)
        signal=sold+np.flatnonzero(np.isfinite(seq)&(seq>mark))[0]
        assert signal//9==t-1
        evening=price[cut-1,j]
        event=dict(j=int(j),first=int(buy),sale=int(sold),signal=int(signal),
            issue=int(t),date=str(dates[t]),signal_day=str(dates[t-1]),
            close='missing' if not np.isfinite(evening) or evening<=0
                else ('lost' if evening.round(12)<=mark else 'retained'))
        future=np.flatnonzero(fills[cut:,j]>0)
        end=int(cut+future[0]) if len(future) else len(k)
        ordered=end
        if end<len(k):
            [ordered]=[q for q in (end-2,end-1) if q>=cut and z['orders'][q,j]>0
                       and q+1+(q%9!=8)==end]
        if not base[t:end//9+1,j].all() or not k[cut:ordered+1,j].all():
            event['outcome']='break'
        elif end==len(k):
            event['outcome']='edge'
        else:
            assert end>=cut+2 and np.isfinite(mo[end,j]) and mo[end,j]>0
            move=100*np.log(mo[end,j]/price[signal,j])/3
            event.update(outcome='filled',at=end,day=str(dates[end//9]),
                 steps=int(end-signal),sessions=int(end//9-signal//9),
                 move=float(move),fee=.05/3)
        rows.append(event)
    return rows


def reconcile(folder,ev):
    rows=list(map(json.loads,(folder/'journal.jsonl').read_text().splitlines()))
    [pin]=[u['output'] for u in rows if u['event']=='PAIR_AGREES' and u['name']=='A']
    assert digest(folder/'A.npz')==pin
    with np.load(folder/'A.npz',allow_pickle=False) as z:
        fills=z['main_fills']
        issues=list(zip(*np.where(z['main_reasons']==3)))
        assert issues==[(v['issue'],v['j']) for v in ev]
        for x in ev:
            j=x['j']
            assert x['first']<x['sale']<=x['signal'] and x['issue']==x['signal']//9+1
            assert fills[x['first'],j]==1 and fills[x['sale'],j]==-1
            if 'at' in x:
                assert fills[x['at'],j]==1 and x['steps']==x['at']-x['signal']
                assert not (fills[x['sale']+1:x['at'],j]>0).any()


def totals(ev):
    bought=[v for v in ev if v['outcome']=='filled']
    missing=[v['date'] for v in ev if v['outcome']!='filled']
    return dict(issues=len(ev),bought=len(bought),without=missing,
        lost=sum(v['close']=='lost' for v in ev),unknown=sum(v['close']=='missing' for v in ev),
        edge=sum(v['outcome']=='edge' for v in ev),
        move=sum(v['move'] for v in bought),fee=sum(v['fee'] for v in bought),
        steps=sum(v['steps'] for v in bought),sessions=sum(v['sessions'] for v in bought))


def verify(first,data,folder,table):
    ev=data['evidence']['coverage'][LABEL]
    reconcile(folder,ev)
    note=LABEL+' '+str(totals(ev))
    brief=dict(data,evidence=dict(data['evidence'],coverage=note))
    return core.verify(first,brief,folder,table)


def calculate(n,folder,emit,view,run):
    compare=old.driver7.live3.compare
    dates=[]
    found=[]
    def before(n,folder,view,days,d,base):
        out=core.before(n,folder,view,days,d,base)
        dates.extend(days)
        return out
    def capture(n,d,g,f,key,lag):
        result=compare(n,d,g,f,key,lag)
        if key=='A' and tuple(lag)==(1,1):
            assert not found and dates and a.CURRENT.started is True
            found.append(records(d,f[0],result,dates))
        return result
    with patch.object(screen7,'before',before),patch.object(old.driver7.live3,'compare',capture):
        data=run(n,folder,emit,view)
    [events]=found
    reconcile(folder,events)
    data['evidence']['coverage']={LABEL:events}
    return data


def main():
    job=sys.argv.pop(1)
    n,attempt=int(sys.argv[1]),sys.argv[2]
    assert __debug__ and (n,attempt)==(345,'01')
    run=old.driver7.calculate
    with core.context(),patch.object(a,'method',method),patch.object(core.review7,'verify',verify), \
         patch.object(old.driver7,'calculate',lambda *args:calculate(*args,run)):
        assert a.count(n)==1309
        if job=='freeze':
            print(len(core.freeze(n)))
        elif job=='flow':
            old.s.main(n,attempt,old.driver7.setup)
        else:
            assert job=='audit'
            import audit7
            assess=audit7.assess
            def wrapped(*args):
                states,files=assess(*args)
                key=f'VERIFY{n}.md'
                files[key]=files[key].replace('python3 -B audit7.py ','python3 -B stage345.py audit ')
                return states,files
            with patch.object(audit7,'assess',wrapped):
                audit7.main(n,attempt)


if __name__=='__main__':
    main()
