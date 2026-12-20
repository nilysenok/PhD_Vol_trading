"""Reconcile loss, profile, common level and tails from 27 immutable receipt bundles."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE/'fundamental_2133'
KEY = ['round','block','h']


def put(name, df, write):
    path = HERE/(name+'.csv')
    raw = df.to_csv(index=False, float_format='%.14g')
    if write:
        with path.open('x') as out:
            out.write(raw)
    assert raw == path.read_text(), name


def old_paths():
    yield BASE/'series_844_883/results'
    for k,n in ((884,5),(1134,10),(1634,10)):
        for i in range(1,n+1):
            yield BASE/f'waves_{k}/results{i}'


def signed(directory):
    receipt = json.loads((directory/'RECEIPT.json').read_text())
    assert receipt['completed'] and not receipt['final_admission']
    for name in ['diagnostics.csv','ledger.csv']:
        assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==receipt['outputs'][name]
    def read(name):
        return pd.read_csv(directory/(name+'.csv'),float_precision='round_trip',dtype={'block':str})
    d = read('diagnostics')
    b = read('ledger')
    annual = b[b.block.isin(['2016','2018'])]
    m = d.merge(annual[KEY+['loss','delta','n','branch']],on=KEY,validate='1:1',suffixes=['','_ledger'])
    assert len(m)==len(annual)==len(d) and (m.branch==m.branch_ledger).all()
    assert (m.branch==m.block.map({'2016':'full','2018':'T2019'})).all()
    for col in [m.delta_ledger,m.level+m.profile,m.low+m.middle+m['tail']]:
        assert (col-m.delta).abs().max() < 1.e-11
    return m


def matrices():
    panel = pd.concat([signed(path) for path in [*old_paths(),SOURCE/'result']]).set_index(KEY).sort_index()
    index = pd.MultiIndex.from_product([range(844,2144),['2016','2018'],[1,5,22]],names=KEY)
    assert panel.index.equals(index)
    base = panel.loss-panel.delta
    assert (np.ptp(base.to_numpy().reshape(-1,6),axis=0)<1.e-11).all()
    assert panel.n.groupby(level=[1,2]).nunique().max()==1
    return {col:panel[col].to_numpy().reshape(-1,6) for col in ['loss','level','profile','tail','over_cost','low','middle']}


def run(write):
    vals = matrices()
    ix = np.arange(844,2134)
    rows=[]
    for tol in (0.,1.e-12):
        def wins(metric,cols):
            z = vals[metric][:,cols]
            return (z[:1290,None,:]+tol < z[None,1290:,:]).all(-1)
        total = wins('loss',slice(None))
        a,b = (wins(c,slice(None)) for c in ('level','profile'))
        both = a & b
        tail = ~wins('tail',[2,5])
        extra = (vals['tail'][1290:,None,[2,5]]+tol < vals['tail'][None,:1290,[2,5]]).all(-1).T
        assert np.all(~extra|tail)
        for j in range(10):
            rows.append(dict(epsilon=tol,model=j+2134,loss=total[:,j].sum(),level=a[:,j].sum(),
                             profile=b[:,j].sum(),both=both[:,j].sum(),new_wins_tail22=extra[:,j].sum(),
                             all_ten=both.all(1).sum()))
        if tol==0:
            print('tail exception',ix[~extra[:,8]],'joint 53?',ix[both.all(1)])
            print('total exceptions',ix[~total[:,8]])
            flags = pd.DataFrame(dict(old=ix,loss2142=total[:,8],level2142=a[:,8],profile2142=b[:,8],
                                       both2142=both[:,8],bothAll=both.all(1),tail2142=extra[:,8]))
            put('dominance',flags,write)
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    put('comparisons',out,write)
    file=SOURCE/'result/trail.csv'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((file.parent/'RECEIPT.json').read_text())['outputs'][file.name]
    data=pd.read_csv(file,dtype={'block':str},float_precision='round_trip')
    ans=[]
    for year in ['2016','2018']:
        y=data[data.block==year].pivot(index='round',columns='h',values='loss')
        assert y.shape==(10,22)
        key=y[[1,5,22]]
        other=y.drop(columns=[1,5,22])
        np.testing.assert_allclose(key.values,vals['loss'][1290:,0 if year=='2016' else 3:3 if year=='2016' else 6],
                                   rtol=0.,atol=1.e-14)
        for x,z in [(2142,2134),(2143,2135),(2136,2134),(2138,2136),(2142,2138),(2142,2140),(2140,2134),(2143,2142)]:
            k=key.loc[x]-key.loc[z]
            others=(other.loc[x]-other.loc[z]).mean()
            total=(y.loc[x]-y.loc[z]).mean()
            assert abs(22*total-3*k.mean()-19*others)<1.e-14
            ans.append(dict(year=year,first=x,base=z,h1=k[1],h5=k[5],h22=k[22],goal=k.mean(),other=others,all=total))
    a=pd.DataFrame(ans)
    print(a.to_string(index=False))
    put('goals',a,write)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in ([],['--write'])
    run(bool(sys.argv[1:]))
