"""Upper bounds for a hindsight selector of old, unchanged quarterly outputs."""
import itertools
import sys
import pandas as pd
import numpy as np
from .joint import HERE,read


def frontier(hits):
    # At most k changes. State holds best score ending on each action.
    n,q=hits.shape
    f=np.tile(hits[:,0].astype(int),(q,1))
    for j in range(1,q):
        f[1:]=np.maximum(f[1:],f[:-1].max(axis=1,keepdims=True))
        f+=hits[:,j]
    result=f.max(axis=1)
    # Independent DP by partition into contiguous segments with one action each.
    g=np.zeros((q+1,q+1),int)
    for length in range(1,q+1):
        for parts in range(1,length+1):
            g[parts,length]=max(g[parts-1,i]+hits[:,i:length].sum(axis=1).max()
                                for i in range(parts-1,length) if parts>1 or i==0)
    np.testing.assert_array_equal(result,g[1:,q])
    assert result[0]==hits.sum(axis=1).max() and result[-1]==hits.max(axis=0).sum()
    return result


def unbounded_choices(hits):
    # Maximal coverage with at most k fixed procedures, freely switched.
    # Bitmasks prevent counting any quarter twice.
    codes={int(x) for x in hits.astype(int) @ (2**np.arange(hits.shape[1]))}
    seen={0}
    out=[]
    while True:
        candidates={a|b for a in seen for b in codes}
        out.append(max(bin(a).count("1") for a in candidates))
        if candidates==seen or out[-1]==hits.any(axis=0).sum():
            break
        seen=candidates
    assert out[-1]==hits.max(axis=0).sum()
    return out


def test():
    rng=np.random.default_rng(1533)
    for _ in range(30):
        x=rng.integers(0,2,size=(4,5))
        paths=list(itertools.product(range(4),repeat=5))
        values=[sum(x[act,i] for i,act in enumerate(p)) for p in paths]
        for j,val in enumerate(frontier(x)):
            assert val==max(v for p,v in zip(paths,values) if sum(a!=b for a,b in zip(p,p[1:]))<=j)
        for j,val in enumerate(unbounded_choices(x)):
            assert val==max(v for p,v in zip(paths,values) if len(set(p))<=j+1)


def run():
    test()
    def all_rows(name):
        return pd.concat([read(name,True),read(name)]+[
            pd.read_csv(HERE/f'results{w}/{name}.csv',float_precision='round_trip') for w in (7,8)],ignore_index=True)
    t=all_rows('ledger')
    d=all_rows('decision')
    q=t[t.block.str.contains('Q')]
    a=d.assign(flag=(d.outer==1)&(d.breadth>=9)).groupby(['round','h']).flag.min().unstack()
    assert len(q)==31200 and len(a)==650
    rows=[]
    for h in (1,5,22):
        for branch in ('full','T2019'):
            part=q[(q.branch==branch)&(q.h==h)]
            x=part.pivot(index='round',columns='block',values='win')
            assert len(x)==650 and not x.isna().any().any()
            for group,v in [('all',x),('annual',x.loc[a.index[a[h]]]),('recent',x.loc[1434:])]:
                if not len(v):
                    continue
                z=v.to_numpy(int)
                f=frontier(z)
                budget=unbounded_choices(z)
                for k,hits in enumerate(f):
                    rows.append(dict(h=h,branch=branch,group=group,n=len(v),switches=k,quarter_max=hits,
                                     pool=k+1,pool_max=budget[min(k,len(budget)-1)]))
                print(h,branch,group,len(v),f.tolist(),budget)
    table=pd.DataFrame(rows)
    p=HERE/'switches.csv'
    if sys.argv[1:]==['--write']:
        with p.open('x') as out:
            out.write(table.to_csv(index=False))
    assert p.read_text()==table.to_csv(index=False)
    print('PASS 30 exhaustive synthetic tests and two recursions')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise SystemExit('Specify --write once or no arguments to replay')
    run()
