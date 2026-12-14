"""Reconstruct old D with only needed predecessors and pass frozen rows to KKT."""
import krug547 as m
from krug547 import ROOT,np,pd,old,H,TICKERS,BAD
import time
def base_D(p,cut):
    base=old.prior.prior.fit(p,cut)
    eligible=p.tp.lt(cut)&p.B.gt(0)&np.isfinite(p.rv)&p.rv.ge(0)&p.h.gt(0)
    z=p.loc[eligible&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))]
    C=old.prior.prior.predict(z,base)[0][:,1]
    width=np.zeros((3,17,7))
    for (h,name),i in z.groupby(['h','ticker']).indices.items():
        w=z.iloc[i]
        width[H.index(h),TICKERS.index(name)]=old.estimate(w[['fast','P22']].to_numpy(),w.breadth.to_numpy(),w.rv.to_numpy()/C[i])
    return base,width

if __name__=='__main__':
    expected=pd.read_csv(ROOT/'precision_547/transfer.csv',float_precision='round_trip')
    ref=pd.concat([pd.read_csv(ROOT/'proverka/early_547/transfer.csv'),pd.read_csv(ROOT/'proverka/TRANSFER_547.csv')])
    assert set(ref.end)=={'2016-12-31','2018-12-31','2019-12-31','2025-12-31','2026-02-03'}
    cache={}
    for end,block in ref.groupby('end'):
        m.EARLY_APPROVED=end<='2018-12-31';m.FINAL_APPROVED=not m.EARLY_APPROVED
        raw=m.read_raw(end);history=m.pairs(raw)
        for cut,b in block.groupby('cut'):
            if not b.n0.ge(22).any():continue
            cutoff=pd.Timestamp(cut);zero=cutoff-2*m.SPLIT
            model=base_D(history,zero)
            z=m.data(history,cutoff)
            rr=z.rv.to_numpy()/old.control_D(z,model)
            cache[end,cut]=(z[['date','tp','h','ticker',*m.CW]].copy(),rr)
        print('checked old baseline',end)
    while not (ROOT/'precision_547/old.csv').is_file() or not (ROOT/'proverka/old547.py').is_file():
        time.sleep(3)
    import old547
    old547.audit(cache,ref,expected)
