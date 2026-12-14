"""KKT at old origin, independently rematch supports, recompute gamma and gain."""
import krug547 as m
from krug547 import ROOT,np,pd
def audit(cache,ref,expected):
    path=ROOT/'precision_547/old.csv'
    idx=['end','cut','h','ticker']
    pars=pd.read_csv(path,float_precision='round_trip').set_index(idx+['j'],verify_integrity=True).sort_index()
    assert pars.k.eq(22).all()
    ref=ref.set_index(idx,verify_integrity=True).sort_index()
    given=expected.set_index(idx,verify_integrity=True).sort_index()
    out=[]
    for (end,cut),(table,rr) in cache.items():
        mid=pd.Timestamp(cut)-m.SPLIT;zero=mid-m.SPLIT
        for (h,ticker),pos in table.groupby(['h','ticker']).indices.items():
            key=(end,cut,h,ticker)
            q=table.iloc[pos];r=rr[pos]
            early=q.tp.lt(zero).to_numpy();n=int(early.sum())
            assert n==ref.loc[key,'n0']
            if n<22:continue
            co=pars.loc[key];assert co.n.eq(n).all()
            np.testing.assert_array_equal(co.index,np.arange(5))
            param=co[['mean','std']].to_numpy();beta=co.beta.to_numpy()
            assert np.max(abs(beta))<=1 and co.pg.le(1e-9).all()
            v=q[m.CW].to_numpy()
            np.testing.assert_allclose(param,[m.standard(col) for col in v[early].T],rtol=1e-12,atol=1e-14)
            X=m.matrix(v,param)
            pg=m.projected(X[early],r[early],np.ones(n),beta)
            assert pg<=1e-9
            y=np.sum(X*beta,axis=1)
            a=(q.date.ge(zero)&q.tp.lt(mid)).to_numpy()
            b=q.date.ge(mid).to_numpy()
            gamma,mean,mask,gain,mass=m.score(m.cells(v),y,r*np.exp(-y),a,b)
            output=int(mask @ (2**np.arange(4))) if gain< -1e-12 else 0
            out.append((*key,pg,gamma,gain if np.isfinite(gain) else 0.,output))
    z=pd.DataFrame(out,columns=idx+['pg','gamma','gain','mask']).set_index(idx).sort_index()
    assert len(z)==ref.n0.ge(22).sum()
    low=pars[pars.n.lt(22)]
    assert low.beta.eq(0.).all() and low.pg.eq(0.).all() and low.n.gt(0).all()
    np.testing.assert_array_equal(low.n,ref.loc[low.index.droplevel('j'),'n0'])
    assert len(pars)==5*len(z)+len(low)
    print('inactive rows',len(low))
    print('old KKT passed',len(z),len(pars),z.pg.max())
    z=z.reindex(given.index,fill_value=0)
    z.to_csv(ROOT/'proverka/OLD_KKT_547.csv')
    np.testing.assert_array_equal(z['mask'],given['mask'])
    np.testing.assert_array_equal(z.gain.lt(-1e-12),given.gain.lt(-1e-12))
    failures=0
    for col in ['gamma','gain']:
        d=(z[col]-given[col]).abs()
        ex=d>1e-14+1e-12*given[col].abs()
        print('max',col,d.max(),'exceedances',ex.sum())
        failures+=ex.sum()
    assert failures==0
    print('PASS old coefficients KKT, moves, thresholds, decisions')
