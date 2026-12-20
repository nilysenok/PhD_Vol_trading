"""One conditional mean for each personal future day, fitted in a joint convex problem."""
import numpy as np
from scipy.linalg import cho_factor,cho_solve


def weights(y,dates,arm):
    active=y>0
    assert not np.isnat(dates[active]).any()
    distinct=np.stack(np.where(active)[1:2]+(dates[active].astype(int),),axis=1)
    n=len(np.unique(distinct,axis=0))
    if arm==3:
        active&=np.isin(np.arange(1,23),[1,5,22])
    count=active.sum(0)
    return (n/(17*(3 if arm==3 else 22)))*active/np.maximum(count,1)


def operator(p,arm):
    # Return the diagonal and off-diagonal entries by column of X.
    assert arm in range(5) and p in (45,47,49,115,117,166,168)
    diag=np.ones((22,p))
    diag[:,11:45]=2
    if p>=115:
        diag[:,47:(166 if p>=166 else 115)]=2
    gamma=484. if arm else 0.
    gain=np.ones((21,p))
    for h in range(1,22):
        if arm>=2:
            for age in range(1,4):
                gain[h-1,6+age]=(age+h+2)/(age+h+3)
        if arm>=3:
            gain[h-1,10]=(h+2)/(h+1)*np.exp(-.2)
    if p>=166:
        gain[:,115:166]=gain[:,10:11]
    diag[:-1]+=gamma*gain*gain
    diag[1:]+=gamma
    return diag,-gamma*gain


def action(b,diag,links):
    v=b*diag
    v[1:]+=links*b[:-1]
    v[:-1]+=links*b[1:]
    return v


def solve(diag,links,X,curvature,rhs):
    # Eliminate a horizon at a time by Schur complements.
    p=X.shape[1]
    eye=np.eye(p)
    projection=[]
    out=np.empty_like(rhs)
    for j in range(22):
        matrix=eye*diag[j]+np.dot(X.T,X*curvature[:,j,None])
        v=rhs[j].copy()
        if j:
            matrix-=links[j-1,:,None]*projection[-1]
            v-=links[j-1]*out[j-1]
        fac=cho_factor(matrix,lower=True,check_finite=False)
        out[j]=cho_solve(fac,v,check_finite=False)
        if j<21:
            projection.append(cho_solve(fac,eye*links[j],check_finite=False))
    for j in range(20,-1,-1):
        out[j]-=np.dot(projection[j],out[j+1])
    return out


def fit(X,R,W,arm):
    p=X.shape[1]
    X=np.ascontiguousarray(X)
    b=np.zeros((22,p))
    diag,links=operator(p,arm)
    for _ in range(70):
        eta=np.dot(X,b.T)
        curvature=W*R*np.exp(-eta)
        grad=np.dot((W-curvature).T,X)+action(b,diag,links)
        direction=solve(diag,links,X,curvature,-grad)
        shifts=np.dot(X,direction.T)
        if np.max(abs(direction))<1e-12 and np.max(abs(shifts))<5e-12:
            out=b+direction
            g=np.dot((W*(1-R*np.exp(np.dot(-X,out.T)))).T,X)+action(out,diag,links)
            assert np.linalg.norm(g)<1e-8 and np.isfinite(out).all()
            return out
        # The self-concordant exponential remainder is controlled by the
        # largest absolute log move. Use full steps near the optimum.
        maxmove=np.max(abs(shifts))
        b+=direction*(1. if maxmove<=.5 else np.log1p(maxmove)/maxmove)
    raise ArithmeticError('No solution after 70 iterations')


def synthetic():
    from . import verify_fit
    rng=np.random.default_rng(2134)
    for p in (45,47):
        x=rng.normal(size=(130,p))
        x[:,2]=x[:,1]+x[:,4]
        r=rng.lognormal(size=(130,22))
        w=rng.uniform(size=r.shape)
        for arm in range(5):
            f=w.copy()
            if arm==3:
                f[:,~np.isin(np.arange(22),[0,4,21])]=0.
            a=fit(x,r,f,arm)
            b=verify_fit.fit(x,r,f,arm)
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
            empty=fit(x,r,f*0,arm)
            assert np.all(empty==0)
            if arm in (0,3,4):
                moved=r.copy()
                moved[:,2]*=2
                alt=fit(x,moved,f,arm)
                dist=np.max(abs(alt[[0,4,21]]-a[[0,4,21]]))
                assert (dist<1e-10 if arm!=4 else dist>1e-6)
    print('PASS ten convex fits, rank deficiency, cold starts, interior-label intervention')


if __name__=='__main__':
    synthetic()
