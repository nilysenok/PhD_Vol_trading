"""Reconcile two previously selected books with the exact same available wallet."""
import json
import sys
from fractions import Fraction
import numpy as np
from book import SCENARIOS,matrices
from k12dev import TEMP,attempt,sha,panel,write
from market import index
from series04.longbook import trade
from series04.verify import replay,settled
from series04.rules180 import scale,normalized
from . import rules236,rules238
from .runner import FOLDER,sources,rights,tails
from .verify import stress
from .verify_loss import verify236,verify238


def select(p,rules,key,h):
    run='r'+str(h)+'a'
    a,b=[r for r in map(json.loads,(FOLDER/'journal.jsonl').read_text().splitlines()) if r['id']==run]
    assert (a['state'],b['state'])==('START','COMPLETE')
    path=TEMP/run/'signals.npz'
    assert sha(path)==b['output'][path.name]
    with np.load(path) as file:
        sig=dict(file)
    assert np.array_equal(sig['days'],p.days.values)
    fn=verify236 if h==236 else verify238
    assert fn(p,sig)[key]==2
    r=rules.rules(p)[key]
    assert np.array_equal(r.signal[p.first:],sig[key+'signal'])
    assert np.array_equal(r.accept[p.first:],sig[key+'accept'])
    return r,sig


def compare(p,books,cfg,sigs):
    funds=np.minimum(cfg.reserve,np.minimum(*[settled(x,cfg,len(p.days)) for x in books.values()]))
    net={}
    for k,b in books.items():
        rows=matrices(p,b,cfg)
        n,x,a,_,_,_=replay(p,sigs[k],b,k,cfg,2,funds)
        assert np.array_equal(n,rows['net']) and np.array_equal(a,rows['active'])
        assert np.allclose(x,rows['exp'],rtol=0,atol=1.e-12)
        net[k]=n
    filled=[v[v['q']>0] for v in books.values()]
    pairs=[{(row['day'],row['j']):row for row in b} for b in filled]
    shared=set(pairs[0])&set(pairs[1])
    same=0
    for i in shared:
        a,b=pairs[0][i],pairs[1][i]
        assert a==b
        same+=int(a['net'])
    other=[b[[(v['day'],v['j']) not in shared for v in b]] for b in filled]
    money=[v['net'].sum()/100 for v in filled]
    diff=net['A']-net['B']
    assert tails(diff,p.split)==stress(diff,p.split)
    return dict(capital=cfg.capital,count=list(map(len,filled)),matches=len(shared),common=same/100,
                net=money,other=[v['net'].sum()/100 for v in other],
                halves=[a.sum()/100 for a in np.split(diff,[p.split])],cut=tails(diff,p.split),
                comparison=normalized(*[scale(p,b) for b in filled]),
                separate=normalized(*[scale(p,b) for b in other]))


def main(name):
    files=sources(236,rules236)+sources(238,rules238)+['PAIR236.md','pair236.py']
    with attempt(name,files,FOLDER) as loc:
        p=panel()
        index(p)
        p.payouts={k:Fraction(v) for k,v in rights(p).items()}
        rules,sigs={},{}
        for key,m,n in [('A',rules236,236),('B',rules238,238)]:
            rules[key],sigs[key]=select(p,m,key,n)
        result={}
        for sc,cfg in SCENARIOS.items():
            b=trade(p,rules,cfg,[('A','B')])
            np.savez_compressed(loc/(sc+'.npz'),**b)
            result[sc]=compare(p,b,cfg,sigs)
        write(loc/'equal.json',result)


if __name__=='__main__':
    main(sys.argv[1])
