"""Reconcile atomic trade exits from already pinned tapes. No signal calculation."""
import json
import numpy as np
from mixed import a,BASE,HERE


def pinned(n,k,attempt='01'):
    path = BASE/str(n)/attempt/(k+'.npz')
    log = HERE/f'log{n}.jsonl'
    if n==107:
        log = path.parent/'journal.jsonl'
    assert a.digest(path.parent/'journal.jsonl')==a.digest(log)
    records = [json.loads(row) for row in log.read_text().splitlines()]
    assert records[-1]['event']=='COMPLETE'
    pin = next(r['output'] for r in records if r.get('name')==k)
    assert a.digest(path)==pin
    return path


def tape():
    with np.load(pinned(98,'A')) as z:
        o,c = z['o'],z['c']
    with np.load(pinned(100,'A')) as z:
        cash = z['paid_all']
    pay = np.zeros_like(c)
    d,j = np.nonzero(cash)
    u = np.isfinite(o).reshape(-1,9,17)[d,:,j]
    assert u.any(1).all()
    pay[d*9+u.argmax(1),j] = cash[d,j]
    return o,c,pay


def recover(path,grid):
    o,c,d = grid
    rows = []
    with np.load(path) as z:
        np.testing.assert_array_equal(np.isfinite(o),z['valid'])
        f = z['main_fills']
        for j in range(17):
            entry = np.flatnonzero(f[:,j]>0)
            sale = np.flatnonzero(f[:,j]<0)
            for i,t in enumerate(entry):
                edge = i==len(sale)
                end = len(f) if edge else sale[i]
                mark = c[np.isfinite(c[:,j]),j][-1] if edge else o[end,j]
                window = np.flatnonzero(d[t+1:end+1,j])+t+1
                gain = np.log(mark/o[t,j])+np.log1p(d[window,j]/o[window,j]).sum()
                rows.append((j,t,end,100/3*(gain-.0005*(1+int(not edge))),int(edge)))
        a.equal(sum(p[3] for p in rows),100*(z['gross']-z['fee']).sum(),'whole episodes')
    return np.array(rows)
