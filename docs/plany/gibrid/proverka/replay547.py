"""Separate computation with KKT-verified coefficients, including fresh B check."""
import krug547 as m
from krug547 import pd,np,ROOT
key=['end','cut','h','ticker']
def read(n,k):
    cert=pd.read_csv(ROOT/f'proverka/PARAMS_KKT_{n}.csv').query('k==@k').set_index(key,verify_integrity=True).sort_index()
    assert len(cert)==4845 and cert.pg.le(1e-9).all() and cert.reported.le(1e-9).all()
    p=pd.read_csv(ROOT/f'precision_{n}/params.csv',float_precision='round_trip').query('k==@k')
    p=p.set_index(key+['j'],verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(cert.index,p.index.droplevel('j').unique())
    assert len(p)==5*len(cert)
    return p

if __name__=='__main__':
    m.FINAL_APPROVED=True
    m.FINAL_OUT=ROOT/'proverka/replay_547'
    m.FINAL_OUT.mkdir(exist_ok=True)
    j=read(546,22);w=read(547,5)
    fit=m.fit
    def from_kkt(p,cutoff,tag):
        base,models=fit(p,cutoff,tag)
        for (h,name),v in models.items():
            idx=(tag,str(pd.Timestamp(cutoff).date()),h,name)
            j1=j.loc[idx];w1=w.loc[idx]
            pa=j1[['mean','std']].to_numpy()
            np.testing.assert_array_equal(pa,w1[['mean','std']].to_numpy())
            np.testing.assert_allclose(pa,v[0],rtol=1e-12,atol=1e-14)
            models[h,name]=(pa,j1.beta.to_numpy(),w1.beta.to_numpy(),*v[3:])
        return base,models
    m.fit=from_kkt
    m.collect_independent()
    assert sum(x['exceed'] for x in m.ROW_COMPARISONS)==0
    m.audit_final()
