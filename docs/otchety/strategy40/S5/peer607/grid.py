"""Simultaneous sign tests over every required comparison; no observations."""
from collections import defaultdict
import math
from .ledger import integer,numeric,AXES,REQUIRED,ADDED,PARTS
from .annual import KEYS,collect,joint,name


def direction(a,b):
    return int(a>b)-int(a<b)


def weak(raw,x):
    seen=float(numeric(raw))
    assert math.isfinite(seen) and math.isfinite(x) and abs(seen-x)<=2.e-12


def pairs(rows,omitted):
    index={}
    disagreement=[]
    for r in rows:
        a,b,p=r['a'],r['b'],r['part']
        assert p in PARTS and (a,b) in REQUIRED+ADDED and (a,b,p) not in index
        index[a,b,p]=r
        for metric in ('net',*AXES):
            lhs,rhs,delta=(numeric(r[x]) for x in (metric+'_a',metric+'_b','delta_'+metric))
            assert abs(lhs-rhs-delta)<=numeric('2e-10')
            if metric=='net':
                continue
            field=r['pass_'+metric]
            if (a,b) in ADDED:
                assert field==''
                assert all(r[f'{metric}_{g}_{h}']=='' for g in ('B7','B4') for h in ('n','nmax'))
                continue
            orig=numeric(omitted[a,b,p,metric,'Y','2015']['original'])
            assert abs(100*orig-delta)<=numeric('2e-10')
            assert field==('PASS' if orig>0 else 'REJECT')
            signs=(direction(orig,0),direction(delta,0),direction(lhs,rhs))
            if len(set(signs))!=1:
                disagreement.append((a,b,p,metric,*signs))
    assert len(index)==82
    return index,disagreement


def verify(records,values,index,count):
    assert count is None or (type(count) is int and count>0)
    by=defaultdict(dict)
    for r in records:
        k=(r['a'],r['b'],r['part'],r['metric'])
        grid=r['grid']
        i=integer(r['mask'])
        target=by[grid,k]
        assert i not in target
        target[i]=r
    assert set(by)=={(grid,k) for k in KEYS for grid in ('B7','B4')}
    results={}
    for grid,size in [('B7',128),('B4',16)]:
        meta,peak,summary=joint(values,grid)
        winners={name(k):k for k in KEYS}
        for k in KEYS:
            den,values_k=meta[k]
            g=by[grid,k]
            assert set(g)==set(range(size))
            n,nmax,holm=summary[k]
            pair=index[k[:3]]
            assert integer(pair[f'{k[3]}_{grid}_n'])==n
            assert integer(pair[f'{k[3]}_{grid}_nmax'])==nmax
            for i,(u,stat) in enumerate(values_k):
                r=g[i]
                winner,maximum=peak[i]
                win_d,win_stats=meta[winners[winner]]
                assert r['winner']==winner and stat<=maximum
                assert (integer(r['win_U']),integer(r['win_D']))==(win_stats[i][0],win_d)
                assert [integer(r[x]) for x in ('L','n','nmax','U','D')]==[size,n,nmax,u,den]
                assert integer(r['holm'])==holm==size
                if count is None:
                    assert r['N']==r['corrected']==''
                else:
                    assert integer(r['N'])==count and integer(r['corrected'])==min(size,n*count)
                if den:
                    weak(r['T'],u/math.sqrt(den))
                else:
                    assert r['T']==''
            results[grid,k]=(n,nmax,holm)
    return results
