"""Independent K554 coefficients by fixed cut, no assessment calculations."""
import hashlib
import krug551 as m
from krug551 import np,pd
ROOT=m.ROOT


def row(h,name,cut,model):
    hi=m.H.index(h);ni=m.TICKERS.index(name)
    result=dict(cut=cut,h=h,ticker=name,n_a=int(model[1][hi,ni]),n_s=int(model[2][hi,ni]))
    fields=['c0','c1','c2','center','med_g','med_f']+[f'{s}{j}' for s in ('mean','std','mu','beta') for j in range(5)]+[f'{s}{k}' for k in (5,22,63) for s in ('a','lo','hi')]
    result.update(dict.fromkeys(fields,np.nan))
    if (h,name) not in model[4]:return result
    median,reg,count,alpha,extreme=model[4][(h,name)]
    parameters,center,beta,c=reg
    result.update(dict(c0=model[3][hi,ni,0],c1=model[3][hi,ni,1],c2=model[3][hi,ni,2],center=c,med_g=median[1],med_f=median[0]))
    for j in range(5):result.update({f'mean{j}':parameters[j,0],f'std{j}':parameters[j,1],f'mu{j}':center[j],f'beta{j}':beta[j]})
    for j,k in enumerate(m.K):
        if count[j]>0:result.update({f'a{k}':alpha[j],f'lo{k}':extreme[j,0],f'hi{k}':extreme[j,1]})
    return result


def main():
    path=ROOT/'deep_551/COEF.csv';author=pd.read_csv(path,dtype={'cut':str},float_precision='round_trip')
    assert len(author)==2295 and not author.duplicated(['cut','h','ticker']).any()
    rows=[]
    for end,cuts in [('2018-12-31',sorted(c for c in author.cut.unique() if c<'2019-01-01')),('2026-02-03',sorted(c for c in author.cut.unique() if c>='2019-01-01'))]:
        m.EARLY_APPROVED=end=='2018-12-31';m.FINAL_APPROVED=not m.EARLY_APPROVED
        raw=m.read_raw(end);history=m.pairs(raw)
        for cut in cuts:
            model=m.fit(history,pd.Timestamp(cut))
            rows.extend(row(h,name,cut,model) for h in m.H for name in m.TICKERS)
            print('RECONSTRUCTED',end,cut,flush=True)
    result=pd.DataFrame(rows);result.to_csv(ROOT/'proverka/COEF_INDEPENDENT_551.csv',index=False)
    keys=['cut','h','ticker'];a=result.set_index(keys).sort_index();b=author.set_index(keys).sort_index()
    pd.testing.assert_index_equal(a.index,b.index);assert set(a.columns)==set(b.columns)
    for c in a:
        np.testing.assert_array_equal(a[c].isna(),b[c].isna(),err_msg=c)
        if c in ('n_a','n_s'):np.testing.assert_array_equal(a[c],b[c],err_msg=c)
        else:np.testing.assert_allclose(a[c],b[c],rtol=1e-12,atol=1e-14,equal_nan=True,err_msg=c)
    maximum=float(np.nanmax(abs(a[b.columns].to_numpy()-b.to_numpy())))
    print('PASS2295models45cuts allcoefficients/cold masks/groups; max',maximum,'SHA256',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__=='__main__':main()
