"""К618. A projected conditional moment for a joint one-step revision."""
import numpy as np
from .joint614 import (ref,calendar,query,transition,auxiliary,issue,past,solve,BREAK)
CHANNELS = 'MIB'
RULES = ('B','XP','Y','Q','S')+tuple(s+t for s in CHANNELS for t in 'RFUC')


def instruments(x,rule):
    group,kind = rule
    if group=='M':
        if kind=='C':
            return np.full_like(x[:,:,:3],1./np.sqrt(3.))
        return x[:,:,3:]
    z = x[:,:,:3]
    if group=='B':
        d = x[:,:,2]
        breadth = np.where(abs(d)>1.e-12,np.sign(d),0.).mean(axis=1)
        z = z*breadth[:,None,None]
    return np.roll(z,-1,axis=1) if kind=='C' else z


def transpose_product(a,b):
    return np.einsum('ij,i...->j...',a,b)/17.


def quadratic(x,pairs,rule):
    k = 7 if rule.endswith('U') else 0
    rho = np.exp(pairs[:,:,k]).ravel()
    a = rho-1.
    d = (x if rule.endswith('F') else pairs[:,:,k+1:k+7]).reshape(-1,6)
    design = rho[:,None]*d
    if rule=='Q':
        return transpose_product(design,design),transpose_product(design,a),None
    z = instruments(x,rule).reshape(-1,3)
    h = np.eye(3)+transpose_product(z,z)
    m,v = transpose_product(z,a),transpose_product(z,design)
    p = v.T@np.linalg.solve(h,v)
    return (p+p.T)*.5,v.T@np.linalg.solve(h,m),(rho,d,z,h,m,v)


def diagnostic(channel,rule,b,values):
    rho,d,z,h,m,v = values
    u = np.einsum('ij,j->i',d,b)
    diff = rho*(np.expm1(-u)+u)
    calc = rho*np.exp(-u)-1.
    approx = m-v@b
    truth = transpose_product(z,calc)
    np.testing.assert_allclose(truth,approx+transpose_product(z,diff),rtol=1.e-10,atol=1.e-10)
    norm = lambda a: np.sqrt(a@np.linalg.solve(h,a))
    return dict(signal=channel,rule=rule,linear=norm(approx),exact=norm(truth),
                avg=diff.mean(),maximum=diff.max())


def objective(X,y,w,P,t):
    def objective(b):
        log = np.einsum('ij,j->i',X,b)
        scaled = y*np.exp(-log)
        cost = np.sum(w*(scaled+log))+11*np.sum(b*b)
        grad = np.einsum('ij,i->j',X,w*(1.-scaled))+22*b
        hess = np.einsum('ij,ik,i->jk',X,X,w*scaled)+22*np.eye(len(b))
        change = np.einsum('ij,j->i',P,b)
        return cost+.5*(b@change)-t@b,grad+change-t,hess+P
    return objective


def minimize(X,y,w,P,t):
    fun = objective(X,y,w,P,t)
    b = np.zeros(X.shape[1])
    v,g,m = fun(b)
    for _ in range(60):
        if np.linalg.norm(g)<1.e-11:
            break
        d = np.linalg.solve(m,g)
        for k in range(48):
            scale = .5**k
            candidate = b-scale*d
            val,a,h = fun(candidate)
            if val<=v-1.e-4*scale*np.sum(d*g) or (
                    val<=v+1.e-13*max(1.,abs(v)) and np.linalg.norm(a)<np.linalg.norm(g)):
                v,g,m,b = val,a,h,candidate
                break
        else:
            break
    if not np.linalg.norm(g)<=1.e-9:
        raise ArithmeticError('score')
    return b,np.linalg.norm(g)


def fit(archive,links,cut):
    _,s,v,r,x = [np.concatenate(a) for a in zip(*archive)]
    t,current,pairs = [np.concatenate(a) for a in zip(*links)]
    if (s>=v).any() or (v>=cut).any() or (t>=cut).any() or np.isnat(v).any() or np.isnat(t).any():
        raise ValueError('maturity')
    ok = x[:,0]>0.
    days,ix,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    wt = 1./count[ix]
    np.testing.assert_allclose(np.bincount(ix,weights=wt),np.ones(len(days)))
    direct = x[ok,1:],r[ok],wt
    if len(np.unique(t))!=len(t):
        raise ValueError('duplicate auxiliary')
    params,rows,diag = {},[],[]
    use = min(len(days),len(t))>=22
    sig = np.linalg.svd(direct[0],compute_uv=False)
    rank = (sig>1.e-10*sig[0]).sum() if len(sig) else 0
    for rule in RULES[2:]:
        data = direct
        if rule=='S':
            aux = auxiliary(current,pairs,'JR')
            data = tuple(np.concatenate(a) for a in zip(direct,aux))
        if not use:
            b,grad = np.zeros(6),0.
        elif rule in ('Y','S'):
            b,grad = solve(*data)
        else:
            p,score,values = quadratic(current,pairs,rule)
            b,grad = minimize(*direct,p,score)
            if rule.endswith('R'):
                for label,beta in [('Y',params['Y'][1]),(rule,b)]:
                    diag.append(diagnostic(rule[0],label,beta,values))
        params[rule] = use,b
        rows.append(dict(rule=rule,n=ok.sum(),dates=len(days),transitions=len(t),
                last=str(v[ok].max()) if ok.any() else '',last_t=str(t.max()) if len(t) else '',
                rank=rank,grad=grad,**{f'b{i}':a for i,a in enumerate(b)}))
    return params,rows,diag
