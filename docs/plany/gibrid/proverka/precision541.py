"""Independent K544A, shifts from independent K544 only."""
import math
from pathlib import Path
import krug541 as m
from krug541 import np,pd
ROOT=m.ROOT


def stable(r,a,b):
    return r*np.exp(-b)*np.expm1(b-a)+(a-b)


def synthetic():
    r=np.array([.5,1.,2.]);a=np.array([.1,-.3,1e-20])
    np.testing.assert_array_equal(stable(r,a,a),0.)
    d=stable(np.array([2.]),np.array([1e-20]),np.array([0.]))[0]
    assert d<0 and np.exp(1e-20)==1 and d==-1e-20
    assert math.fsum([1e20,1.,-1e20])==1.
    print('PASS precision synthetic ties, sub-ULP forecast change, exact summation',flush=True)


def reconstruct():
    m.EARLY_APPROVED=True;rows=[]
    for branch,year in [('full',2016),('T2019',2018)]:
        raw=m.read_raw(f'{year}-12-31');pairs=m.attach(raw,m.control.pairs(raw))
        start=pd.Timestamp(f'{year}-01-01');end=pd.Timestamp(f'{year}-12-31');model=m.fit(pairs,start)
        z=pairs.loc[pairs.date.between(start,end)&pairs.tp.between(start,end)&pairs.B.gt(0)&pairs.rv.gt(0)&pairs.h.gt(0)]
        for h in m.H:
            q=z.loc[z.h.eq(h)];v,_,D,_,change=m.all_predict(q,model)
            ratio=q.rv.to_numpy()/D
            for j,k in enumerate(m.K):
                variants=[('D',None)]+{0:[('R',3)],1:[('negative',4),('peers',5)],2:[('skip',6)]}[j]
                for variant,index in variants:
                    b=np.zeros(len(q)) if index is None else change[:,index]
                    controls=D if index is None else v[:,index]
                    diff=stable(ratio,change[:,j],b)
                    loss_main=m.loss(q.rv.to_numpy(),v[:,j]);loss_control=m.loss(q.rv.to_numpy(),controls)
                    ordinary=pd.DataFrame(dict(a=loss_main,b=loss_control)).groupby(q.ticker.to_numpy()).mean()
                    for name in m.TICKERS:
                        use=q.ticker.eq(name).to_numpy();delta=math.fsum(diff[use])/int(use.sum())
                        rounded=ordinary.loc[name,'a']-ordinary.loc[name,'b']
                        rows.append(dict(branch=branch,h=h,k=k,variant=variant,ticker=name,delta=delta,rounded=rounded,win=bool(delta<0),old_win=bool(rounded<0)))
        print('RECONSTRUCTED',branch,flush=True)
    own=pd.DataFrame(rows);assert len(own)==714
    own.to_csv(ROOT/'proverka/PRECISION_SIGNS_541.csv',index=False)
    return own


def compare(own):
    path=ROOT/'precision_541/signs.csv'
    assert path.is_file(),'Wait for author precision table'
    key=['branch','h','k','variant','ticker'];a=own.set_index(key).sort_index();b=pd.read_csv(path).set_index(key).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    np.testing.assert_allclose(a.delta,b.delta,rtol=1e-12,atol=1e-14)
    for c in ('win','old_win'):a[c]=a[c].astype(str).str.lower().isin(['true','1']);b[c]=b[c].astype(str).str.lower().isin(['true','1'])
    discrepancy=pd.DataFrame(dict(delta_own=a.delta,delta_author=b.delta,win_own=a.win,win_author=b.win,rounded_own=a.rounded,rounded_author=b.rounded,old_own=a.old_win,old_author=b.old_win))
    discrepancy.loc[(a.win!=b.win)|(a.old_win!=b.old_win)].to_csv(ROOT/'proverka/PRECISION_DIFFERENCES_541.csv')
    print('Old rounded-win differences',int((a.old_win!=b.old_win).sum()),'precise-win differences',int((a.win!=b.win).sum()),'max_delta',float(abs(a.delta-b.delta).max()),flush=True)
    np.testing.assert_array_equal(a.win,b.win)
    print('PASS714 strict signs from expm1, old rounded counts retained separately',flush=True)


if __name__=='__main__':
    synthetic()
    path=ROOT/'proverka/PRECISION_SIGNS_541.csv'
    own=pd.read_csv(path) if '--compare-only' in __import__('sys').argv else reconstruct()
    compare(own)
