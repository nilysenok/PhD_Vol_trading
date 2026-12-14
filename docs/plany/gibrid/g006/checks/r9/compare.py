"""Reconstruct every stored primary channel from the row-wise table and q."""
from audit import *
P=RES/'r9/out'


def direct(L,groups,s,q,loga,threshold):
    dl=di=raw=0.
    extrema=[]
    for g,(sl,p,mass) in enumerate(groups):
        k=L[sl]
        x=np.log2(q[g])[None,:]-s*k
        x-=x.max(axis=1,keepdims=True)
        a=np.exp2(x)
        a/=a.sum(axis=1,keepdims=True)
        assert np.min(a)>=0 and np.isfinite(a).all()
        assert np.max(np.abs(a.sum(axis=1)-1))<=5e-14
        marginal=np.einsum('ij,i->j',a,p)
        lr=np.log2(a,where=a>0,out=np.zeros_like(a))
        lr-=np.log2(marginal,where=marginal>0,out=np.zeros_like(marginal))
        dl+=mass*np.dot(p,(a*k).sum(axis=1))
        di+=mass*np.dot(p,(a*lr).sum(axis=1))
        raw+=mass*np.dot(p,loga[sl])
        lhs=np.einsum('ij,i->j',np.exp2(loga[sl,None]-s*k),p)
        assert (lhs<=1-1.e-10).all() and (lhs>=0).all()
        extrema.append(lhs.max())
    return dl,di,raw-s*threshold,np.array(extrema)


def csv(folder,name):
    return pd.read_csv(folder/(name+'.csv'),float_precision='round_trip')


def same(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2e-11)


def main():
    F,y,labels=sources()
    matrix=csv(P,'matrix')
    primary=csv(P,'summary')
    mine=csv(HERE,'summary')
    traces=csv(P,'trace')
    records=[]
    assert len(primary)==6
    for decoder in ('index','rank','grid'):
        act,L=loss_table(F,y,decoder)
        row=matrix[matrix.decoder==decoder].iloc[0].to_list()
        assert digest(act) in row and digest(L) in row,(decoder,digest(act),digest(L),row)
        assert digest(np.take_along_axis(F,act,axis=1)) in row
        for mode in ('all','ticker'):
            w,ix=groupings(labels,mode)
            groups=partition(L,w,ix)
            tt=traces.query('decoder==@decoder and mode==@mode').set_index('step',verify_integrity=True)
            fixed=mine.query('decoder==@decoder and mode==@mode').iloc[0]
            vals=primary.query('decoder==@decoder and mode==@mode').iloc[0]
            for key in ('lower','upper','b','c','gap','D','best_lower','best_upper'):same(fixed[key],vals[key])
            with np.load(P/f'{decoder}_{mode}.npz') as c,np.load(HERE/f'{decoder}_{mode}.npz') as own:
                for key in ('first','constant'):np.testing.assert_array_equal(c[key],own[key])
                for key in ('s','q','loga','max_lhs'):
                    same(c[key],own[key])
                    print(decoder,mode,key,'max',np.abs(c[key]-own[key]).max())
                best_l=0.;best_u=np.inf
                assert len(c['s'])==len(tt)
                for step,s in enumerate(c['s']):
                    q=c['q'][step];loga=c['loga'][step]
                    assert q.min()>0 and np.isfinite(q).all() and np.isfinite(loga).all()
                    same(q.sum(axis=1),1.)
                    el,info,dual,extreme=direct(L,groups,s,q,loga,D)
                    same(extreme,c['max_lhs'][step])
                    for key,x in [('s',s),('loss',el),('info',info),('dual',dual),('max_lhs',extreme.max())]:
                        same(x,tt.loc[step,key])
                    assert (el<=D-1e-8)==bool(tt.loc[step,'bisect_feasible'])
                    if tt.loc[step,'feasible']:
                        assert el<=D
                        best_u=min(info+PAD,best_u)
                    best_l=max(best_l,dual-PAD)
                    same(max(0.,dual-PAD),tt.loc[step,'lower'])
                    same(info+PAD if tt.loc[step,'feasible'] else np.inf,tt.loc[step,'upper'])
                    if step==vals.best_upper:assert el<=D-1e-8
                    records.append(dict(decoder=decoder,mode=mode,step=step,s=s,loss=el,info=info,dual=dual,
                                        max_lhs=extreme.max(),n_lhs=len(groups)*L.shape[1]))
                same(best_l,vals.lower)
                same(best_u,vals.upper)
                same(vals.first_info,fixed.oracle)
                print('PASS',decoder,mode,vals.lower,vals.upper,vals.status,flush=True)
    records=pd.DataFrame(records)
    records.to_csv(HERE/'direct.csv',index=False)
    print('PASS all',len(records),'channels and',records.n_lhs.sum(),'dual columns')


if __name__=='__main__':main()
