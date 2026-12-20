"""Replay only the fixed H reference, reconstruct and audit the observed price path."""
from hashlib import sha256
from unittest.mock import patch
import json
import sys
import numpy as np
import stage330 as core
from stage330 import a,old,screen7
from flow7 import digest
from live3 import dated148,author70,peer70


def path(d,base):
    o,c,k=(d['hour_'+name].reshape(-1,17) for name in ('o','c','k'))
    rights=base.repeat(9,axis=0)
    steps=dated148.clock(rights)
    x,y=[m.execute(o,k,rights,steps,1,1,False) for m in (author70,peer70)]
    for name in ('orders','fills','held'):
        np.testing.assert_array_equal(x[name],y[name])
    assert np.array_equal(np.isfinite(o),np.isfinite(c))
    y['held']=y['held'].astype(bool)
    held=x['held']
    trades=x['fills']
    values=np.zeros_like(o)
    for j in range(17):
        times=np.flatnonzero(np.isfinite(o[:,j]))
        opened=o[times,j]
        closed=c[times,j]
        assert min(opened,default=1)>0 and min(closed,default=1)>0
        values[times,j]+=held[times,j]*np.log(closed/opened)
        values[times[1:],j]+=held[times[:-1],j]*np.log(opened[1:]/closed[:-1])
    daily=(values-.0005*np.abs(trades)).reshape(-1,9,17).sum((1,2))/3
    # Carry the last marked price over all missing hours, including a change of rights.
    check=np.zeros(len(daily))
    last=np.full(17,np.nan)
    for i in range(len(o)):
        valid=np.isfinite(o[i])
        previous=y['held'][i-1] if i else np.zeros(17,bool)
        assert not y['fills'][i,~valid].any()
        assert np.array_equal(previous[~valid],y['held'][i,~valid])
        held_before=valid&previous
        held_after=valid&y['held'][i]
        move=np.log(o[i,held_before]/last[held_before]).sum()
        move+=np.log(c[i,held_after]/o[i,held_after]).sum()
        check[i//9]+=(move-.0005*np.count_nonzero(y['fills'][i]))/3
        last[valid]=c[i,valid]
    np.testing.assert_allclose(daily,check,rtol=0.,atol=1.e-12)
    return x,daily


def hashes(record):
    return {k:sha256(record[k].astype('i1').tobytes()).hexdigest()
            for k in ('orders','fills','held')}


def before(n,folder,view,dates,d,base):
    assert n==344
    out=core.before(n,folder,view,dates,d,base)
    book,daily=path(d,base)
    money=np.rint(daily*1.e12).astype(np.int64)
    money.setflags(write=False)
    out['features']['price_h']=money
    out['evidence']['coverage']=dict(hashes=hashes(book),daily=daily[d['row']].tolist())
    return out


def reconcile(folder,ev):
    rows=list(map(json.loads,(folder/'journal.jsonl').read_text().splitlines()))
    [pin]=[u['output'] for u in rows if u['event']=='PAIR_AGREES' and u['name']=='H']
    assert digest(folder/'H.npz')==pin
    with np.load(folder/'H.npz',allow_pickle=False) as z:
        assert hashes({k:z['main_'+k] for k in ev['hashes']})==ev['hashes']
        raw=z['night']+z['intra']-z['fee']
        np.testing.assert_allclose(raw,ev['daily'],rtol=0.,atol=1.e-12)
    return float(np.max(np.abs(raw-ev['daily'])))


def verify(first,data,folder,table):
    ev=data['evidence']['coverage']
    diff=reconcile(folder,ev)
    note=f'С H сверено {len(ev["daily"])} дней и все позиции, приказы, исполнения. Погрешность {diff:.3g}'
    brief=dict(data,evidence=dict(data['evidence'],coverage=note))
    return core.verify(first,brief,folder,table)


def main():
    job=sys.argv.pop(1)
    n,attempt=int(sys.argv[1]),sys.argv[2]
    assert __debug__ and (n,attempt)==(344,'01')
    run=old.driver7.calculate
    def calculate(n,folder,emit,view):
        data=run(n,folder,emit,view)
        reconcile(folder,data['evidence']['coverage'])
        return data
    with core.context(),patch.object(screen7,'before',before),patch.object(core.review7,'verify',verify), \
         patch.object(old.driver7,'calculate',calculate):
        if job=='freeze':
            assert a.count(n)==1281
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
                files[key]=files[key].replace('python3 -B audit7.py ','python3 -B stage344.py audit ')
                return states,files
            with patch.object(audit7,'assess',wrapped):
                audit7.main(n,attempt)


if __name__=='__main__':
    main()
