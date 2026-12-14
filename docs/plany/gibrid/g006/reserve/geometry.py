"""R1, matrix diagnostics. No forecasting."""
import hashlib
import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()


def duplicates(f,x):
    seen = {}
    first = []
    close = []
    for j in range(f.shape[1]):
        k = seen.setdefault(digest(f[:,j]),j)
        if not np.array_equal(f[:,k],f[:,j]):
            raise ValueError('hash collision')
        first.append(k)
    # A single distinguishing entry is enough to exclude a pair.
    for j in range(1,x.shape[1]):
        cols = np.arange(j)
        for group in np.array_split(np.arange(len(x)),min(16,len(x))):
            if not len(cols):
                break
            ref = x[group,j,None]
            cols = cols[np.abs(x[np.ix_(group,cols)]-ref).max(axis=0)<=1e-10]
        close.extend((i,j) for i in cols)
    return np.array(first),close


def covariance(a,w):
    if not (np.isfinite(a).all() and (w>0).all() and np.isfinite(w).all()):
        raise ValueError('inputs')
    x = a-a[:1,:]
    fixed = (x==0).all(axis=0)
    z = x-(x*(w/w.sum())[:,None]).sum(axis=0)
    scaled = z*np.sqrt(w/w.sum())[:,None]
    with np.errstate(all='raise'):
        upper = dsyrk(1.,np.asfortranarray(scaled),trans=1)
        c = upper+np.triu(upper,1).T
    np.testing.assert_allclose(c.diagonal(),(scaled*scaled).sum(axis=0),rtol=1.e-10,atol=0.)
    if not (np.isfinite(c).all() and np.array_equal(c.diagonal()==0,fixed)):
        raise ValueError('numerical covariance')
    return (c+c.T)/2,~fixed


def correlation(c,active):
    sub = c[np.ix_(active,active)]
    s = np.sqrt(sub.diagonal())
    r = sub/s[:,None]/s[None,:]
    if not np.isfinite(r).all() or (np.abs(r)>1+1e-10).any():
        raise ValueError('correlation')
    return (r+r.T)/2


def spectral(c):
    p = len(c)
    trace = np.trace(c)
    if trace==0:
        return np.zeros(p),np.empty((p,0)),(p,0.,0.,0.,0,0)
    e,u = eigh(c,driver='evd')
    e,u = e[::-1],u[:,::-1]
    if e[-1] < -1e-10*e[0] or not np.isclose(e.sum(),trace,rtol=1e-12,atol=0.):
        raise ValueError('eigenvalues')
    e = np.maximum(e,0.)
    prob = e[e>0]/e.sum()
    k = int(np.searchsorted(np.cumsum(prob),.9)+1)
    space = int(np.sum(e>=e[k-1]-1e-10*e[0]))
    ent = np.exp(-(prob*np.log(prob)).sum())
    return e,u[:,:space],(p,trace,ent,1/(prob**2).sum(),k,space)


def cluster(r):
    _,labels = connected_components(csr_matrix(r>=.95),directed=False)
    return [(np.flatnonzero(labels==i)[0],(labels==i).sum()) for i in labels]


def geometry(out,cache,a,w,names,period,subset,matrix):
    key = (period,subset,matrix)
    c,active = covariance(a,w)
    out['constants'].extend([(*key,name) for name in names[~active]])
    payload = dict(names=names,active=names[:0],upper=np.empty(0),basis=np.empty((len(c),0)))
    for kind in (['C','R'] if period=='all' else ['C']):
        b = c if kind=='C' else correlation(c,active)
        e,u,metrics = spectral(b)
        out['rank'].append((*key,kind,*metrics))
        out['spectrum'].extend([(*key,kind,k,x) for k,x in enumerate(e,1)])
        if kind=='C' and matrix in ('X','D'):
            payload['basis'] = u
        elif kind=='R':
            names_r = names[active]
            payload.update(active=names_r,upper=b[np.triu_indices(len(b),1)])
            if matrix in ('X','D'):
                out['clusters'].extend([(subset,matrix,names_r[i],names_r[j],cnt)
                                        for i,(j,cnt) in enumerate(cluster(b))])
    np.savez_compressed(cache/('_'.join(key)+'.npz'),**payload)
    return c,payload['basis']


def run_geometry(out,cache,matrices,w,names,halves,first):
    for key,a in matrices.items():
        geometry(out,cache,a,w,names,'all','all',key)
        if key not in ('X','D'):
            continue
        take = first==np.arange(len(first))
        geometry(out,cache,a[:,take],w,names[take],'all','unique',key)
        _,u = geometry(out,cache,a[halves],w[halves],names,'H1','all',key)
        c,_ = geometry(out,cache,a[~halves],w[~halves],names,'H2','all',key)
        ratio = (np.einsum('ij,ij->',u,np.einsum('ij,jk->ik',c,u,optimize=False))/np.trace(c)) if np.trace(c)>0 else np.nan
        out['transfer'].append((key,ratio))
