"""Numerical comparison only, reuse the initial direct active-set check. No loss evaluation."""
import sys
import hashlib
import pyarrow.parquet as pq
import krug529 as k
from krug529 import np,pd,DATA,ROOT

NAME='H529_P63'
FIELDS=['ticker','date','B',NAME]
INPUT=['ticker','date','C','M','L','w','D','f_harj',k.BASE]
LIMITS=dict(full='2025-12-31',T2019='2019-12-31',extended='2026-02-03')


def synthetic():
    a=np.array([.1,.2])
    assert k.projected(a[:0],a[:0],a[:0])==1
    assert k.projected(np.array([2.,3.]),a,a)==1
    x=np.array([1.3,1.8])
    assert k.projected(x,a,np.array([2.,3.]))==(17+3.1)/19
    # More than 2^53 outside the active interval. The fixed contribution is constant.
    z=np.r_[2.**55,x]
    assert k.projected(z,np.r_[.04,a],np.r_[.04,2.,3.])==(17+3.1)/19
    print('PASS empty, fixed, interior and dominant fixed contribution',flush=True)


def bounded(path,fields,end):
    filtered=pd.read_parquet(path,columns=fields,filters=[('date','<=',pd.Timestamp(end))])
    assert len(filtered)==pq.ParquetFile(path).metadata.num_rows
    assert filtered.date.le(end).all() and filtered.ticker.nunique()==17
    assert not filtered.duplicated(['ticker','date']).any()
    return filtered.sort_values(['ticker','date']).reset_index(drop=True)


def check():
    k.FINAL_APPROVED=True
    report=[]
    for period,end in LIMITS.items():
        raw,pairs=k.final_history(period)
        for h in k.H:
            path=DATA/f'krug_529a/{NAME}_{period}_h{h}.parquet'
            saved=bounded(path,FIELDS,end)
            base=bounded(DATA/f'krug_152/{k.BASE}_{period}_h{h}.parquet',INPUT,end)
            pd.testing.assert_frame_equal(saved[['ticker','date']],base[['ticker','date']],check_exact=True)
            u=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
            X,ready=k.levels(raw,pairs,base.assign(h=h),u,period)
            f,b,_=k.mixture(base,X,ready[:,2],2)
            assert np.isfinite(f).all() and (f>0).all() and np.isfinite(b).all()
            np.testing.assert_array_equal(f[~ready[:,2]],base[k.BASE].to_numpy()[~ready[:,2]])
            np.testing.assert_array_equal(b[~ready[:,2]],0)
            np.testing.assert_allclose(f,saved[NAME],rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(b,saved.B,rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(np.log(saved[NAME]/base[k.BASE]),saved.B,rtol=1e-12,atol=1e-14)
            row=dict(period=period,h=h,n=len(saved),without_B22=int((~ready[:,2]).sum()),
                     max_dF=float(abs(f-saved[NAME]).max()),max_dB=float(abs(b-saved.B).max()),
                     sha256_filtered=hashlib.sha256(pd.util.hash_pandas_object(saved,index=False).to_numpy().tobytes()).hexdigest())
            print(row,flush=True)
            report.append(row)
    result=pd.DataFrame(report)
    assert len(result)==9 and result.n.sum()==250681
    result.to_csv(ROOT/'proverka/NUMERICS_529A.csv',index=False)
    print('PASS 250681 positions on 9 matched arrays, no evaluation losses or statistics',flush=True)


if __name__=='__main__':
    synthetic()
    if sys.argv[1:]==['--files-ready']:check()
