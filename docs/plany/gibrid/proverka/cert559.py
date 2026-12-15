"""Normal equations on independently recreated source rows and personal transformations."""
import krug559 as m
from compare559 import np,pd,read,table,src,dst,key
from functools import lru_cache

def certificate(z,context,ref,out):
    labels=z.target_jump.gt(0.).to_numpy(dtype=float)
    ratio=z.rv.to_numpy()/z.B.to_numpy()
    for k,t in m.KEYS:
        idx=(*[context[n] for n in ('cut','h','ticker')],k,t)
        r=ref.loc[idx]
        assert int(r.n)==len(z)
        if not r.active:
            assert len(z)<22 or len(set(labels))<=1 or r.c==0.
            continue
        x=z[list(m.fields(k,t))].to_numpy(dtype=float)
        a=np.zeros_like(x)
        for j,col in enumerate(x.T):
            if np.ptp(col)==0:
                assert r[f'b{j}']==0
            else:
                s=np.tanh((col-col.mean())/col.std())
                a[:,j]=s-s.mean()
        y=ratio-r.c-r.d if t=='T' else labels-r.q
        b=np.array([r[f'b{j}'] for j in range(a.shape[1])])
        err=(a*b).sum(1)-y
        residual=np.max(np.abs((a*err[:,None]).sum(0)+22*b))
        limit=1.e-9*max(1.,np.max(np.abs((a*y[:,None]).sum(0))))
        assert residual<=limit and r.residual<=limit
        out.append(dict(zip(key,idx),ours=residual,saved=r.residual,limit=limit))

def verify(p,cut,ref,out):
    keep=p.tp.lt(cut)&p.date.ge(m.START)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(m.BAD))
    for (h,t),z in p[keep].groupby(['h','ticker']):
        certificate(z.sort_values('date'),dict(cut=str(cut.date()),h=h,ticker=t),ref,out)

def early():
    m.EARLY_APPROVED=True
    ref=table(read(src/'COEF.csv'),key)
    out=[]
    for end in ('2016-12-31','2018-12-31'):
        p=m.pairs(m.read_raw(end))
        for cut in pd.period_range('2015Q1',str(int(end[:4]))+'Q1',freq='Q'):
            verify(p,cut.start_time,ref,out)
    result=pd.DataFrame(out)
    result.to_csv(dst/'normal.csv',index=False)
    got=table(result.drop_duplicates(),key)
    pd.testing.assert_index_equal(got.index,ref[ref.active].index)
    print('PASS normal',len(got),len(result),got.ours.max(),(got.ours/got.limit).max())
if __name__=='__main__':early()
