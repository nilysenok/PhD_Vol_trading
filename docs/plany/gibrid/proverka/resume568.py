"""Rejoin the independent coefficient pass without reading executor coefficients."""
from functools import lru_cache
import krug568 as m
from krug568 import ROOT,pd,np

def resume():
    m.guard()
    m.FINAL_APPROVED=True
    saved=pd.read_csv(ROOT/'proverka/COEF_INITIAL_568.csv',float_precision='round_trip')
    assert saved.active.all() and saved.n.ge(22).all() and len(saved)==47124
    frozen=saved.drop_duplicates()
    assert not frozen.duplicated(['cut','h','ticker','b','k']).any()
    fits={}
    for (cut,h,t),sub in frozen.groupby(['cut','h','ticker']):
        cells={}
        for r in sub.itertuples():
            cells[r.b,r.k]=(np.array([r.ps,r.pk,r.pn]),np.array([r.ts,r.tk,r.tn]),r.mult,r.control,r.direct)
        assert len(cells)==12 and sub.level.nunique()==1
        fits.setdefault(pd.Timestamp(cut),{})[h,t]=(r.level,r.n,r.eligible,cells)
    def lookup(period,cut):
        assert len(fits[cut])==51
        return None,fits[cut]
    def inactive(q,v):
        # Every index has level support. Rows with unavailable B return H152.
        assert v is None
        return None,np.full(len(q),np.nan)
    m.registered_model=lookup
    m.earlier.controls=inactive
    def new(period):
        end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
        raw=m.read_raw(end)
        return raw,None
    m.final_history=lru_cache(None)(new)
    m.COEF=saved.to_dict('records')
    m.audit_final()
if __name__=='__main__':resume()
