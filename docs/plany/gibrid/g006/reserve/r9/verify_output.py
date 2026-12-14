"""Integrity and bookkeeping checks on R9 outputs. No source panel access."""
import csv
from decimal import Decimal as D
import numpy as np
from run import ROOT,OUT,sha


def read(name):
    with (OUT/f'{name}.csv').open() as f:
        return list(csv.DictReader(f))


def main():
    hashes=read('manifest')
    assert all(sha(ROOT/d['path'])==d['sha256'] for d in hashes)
    assert len(read('inputs'))==1053 and len(read('groups'))==17
    trace=read('trace')
    precise=read('precision')
    assert len(read('summary'))==6
    for d in read('summary'):
        key=d['decoder']+'_'+d['mode']
        select=lambda r:r['decoder']==d['decoder'] and r['mode']==d['mode']
        rows=[r for r in trace if select(r)]
        assert D(d['lower'])==max(D(r['lower']) for r in rows)
        assert D(d['upper'])==min(D(r['upper']) for r in rows)
        assert D(d['lower'])<=D(d['upper'])<=D(d['first_info'])+D('1e-9')
        assert {d['best_lower'],d['best_upper']}=={r['step'] for r in precise if select(r)}
        with np.load(OUT/f'{key}.npz',allow_pickle=False) as z:
            assert len(z['s'])==len(rows) and sum(z['counts'])==4284
            assert np.all(z['q']>0) and np.isfinite(z['loga']).all()
            assert z['max_lhs'].max()<=1-1.e-10
            assert abs(z['q'].sum(axis=-1)-1.).max()<1.e-12
            for k,r in enumerate(rows):
                assert float(r['s'])==z['s'][k] and float(r['max_lhs'])==z['max_lhs'][k].max()
    reg=read('registry')
    for field,n in dict(attempts=3,pairs=3,bounds=12,aux_bc=12,diagnostic_numbers=24,full=0,forecast=0).items():
        assert sum(int(x[field]) for x in reg)==n
    print('PASS SHA',len(hashes),'slopes',len(trace),'precision checks',len(precise))


if __name__=='__main__':
    main()
