"""К653. Path sums indexed by first visit and first return."""
import numpy as np


def fit(z):
    ok = np.isfinite(z).all(axis=1)
    ix = np.flatnonzero(ok[1:]&ok[:-1])
    d = z.shape[1]
    if not len(ix):
        return np.zeros((2,d,d)),np.zeros(d),1.,ix,False
    mean = z[ix].mean(axis=0)
    x = z[ix]-mean
    y = z[ix+1]-z[ix+1].mean(axis=0)
    v = np.einsum('ti,tj->ij',x,x)+22.*np.eye(d)
    m = np.einsum('ti,tj->ij',y,x)
    raw = np.linalg.solve(v,m.T).T
    u,s,r = np.linalg.svd(raw,full_matrices=False)
    valid = len(ix)>=22 and s[0]>1.e-12 and s[0]-s[1]>1.e-10*s[0]
    rank = u[:,:1]*s[0]*r[:1]
    np.fill_diagonal(rank,np.diag(raw))
    q = max(1.,s[0],np.linalg.norm(rank,2))
    a = raw/q
    if np.max(abs(np.einsum('ij,jk->ik',a,v)-m/q))>1.e-10*(1.+abs(m).max()):
        raise ArithmeticError('normal equations')
    return np.stack((a,rank/q)),mean,q,ix,valid


def tableaux(a,n):
    # For each i, enumerate donors and the final link b into i.
    d = len(a)
    i = np.arange(d)[:,None]
    j = np.where(~np.eye(d,dtype=bool))[1].reshape(d,d-1)
    alpha = np.diag(a)[:,None]
    b,c = a[i,j],a[j,i]
    diag = np.diag(a)[j]
    q = a[j[:,:,None],j[:,None,:]]
    off = q.copy()
    off[:,np.arange(d-1),np.arange(d-1)] = 0.
    # Bridge placebo leaves the initial source column fixed.
    perm = np.broadcast_to(np.arange(d-1)[:,None],(d-1,d-1)).copy()
    for col in range(d-1):
        ids = np.flatnonzero(np.arange(d-1)!=col)
        perm[ids,col] = np.roll(ids,-1)
    fake = b[:,perm]
    full = np.eye(d)
    total = full.copy()
    history = [np.ones_like(alpha)]
    own = [np.ones_like(alpha)]
    entry = [np.zeros_like(b)]
    departure = [np.zeros_like(b)]
    leave = b.copy()
    previous = np.ones_like(diag)
    diff = np.zeros_like(q)
    one,bridge,back,other,xone,xbridge = np.zeros((6,d,d-1))
    for m in range(1,n+1):
        full = np.einsum('ij,jk->ik',a,full)
        total += full
        history.append(np.diag(full)[:,None])
        own.append(alpha*own[-1])
        entry.append(leave)
        departure.append(leave*c)
        leave = np.einsum('bi,bij->bj',leave,q)
        one = alpha*one+b*previous
        bridge = alpha*bridge+np.einsum('bi,bij->bj',b,diff)
        xone = alpha*xone+b*np.roll(previous,-1,axis=1)
        xbridge = alpha*xbridge+np.einsum('bij,bij->bj',fake,diff)
        back = alpha*back
        other = np.zeros_like(b)
        for t in range(1,m+1):
            other += (history[m-t]-own[m-t])*entry[t]
            if t>=2:
                back += history[m-t]*departure[t-1]
        diff = np.einsum('bij,bjk->bik',q,diff)+off*previous[:,None,:]
        previous = previous*diag
        if abs(one+bridge+other-full[i,j]).max()>1.e-10:
            raise ArithmeticError('external paths')
        if abs(back.sum(axis=1,keepdims=True)+own[m]-history[m]).max()>1.e-10:
            raise ArithmeticError('own paths')
        yield np.stack((one,bridge,back,other,xone,xbridge)),own[m]
    residue = np.einsum('ij,jk->ik',np.eye(d)-a,total)
    target = np.eye(d)-np.einsum('ij,jk->ik',a,full)
    if abs(residue-target).max()>1.e-10:
        raise ArithmeticError('sum of powers')


def routes(a,n):
    d = len(a)
    i,j = np.where(~np.eye(d,dtype=bool))
    acc = np.zeros((9,d,d))
    memory = np.ones(d)
    for m,(rows,own) in enumerate(tableaux(a,n),1):
        acc[:6,i,j] += rows.reshape(6,-1)
        if m==1:
            acc[6,i,j] = rows[0].ravel()
        if m==2:
            acc[7:9,i,j] = rows[1:3].reshape(2,-1)
        memory += own.ravel()
    return acc/(n+1),memory/(n+1)


def apply(a,weights,x,mark):
    # Output order R,L,E,G,U,C for each of S,V,A.
    t,d = x.shape
    donors = np.where(~np.eye(d,dtype=bool))[1].reshape(d,d-1)
    out = np.zeros((t,d,3,6))
    def act(m):
        return np.einsum('ij,tj->ti',m,x)
    for k,index in enumerate((0,5)):
        for j in (0,1):
            out[:,:,j,index] = act(weights[k,j])
        out[:,:,2,index] = x*np.einsum('ij,tj->ti',weights[k,2],mark)
    w = weights[0]
    out[:,:,0,1] = act(w[4])
    out[:,:,1,1] = act(w[5])
    # The stride of a mixed advanced index depends on the number of dates.
    # Accumulate in fixed donor order even when evaluating a single prefix.
    shifted = np.zeros_like(x)
    for k in range(d-1):
        contribution = w[2,np.arange(d),donors[:,k]]
        shifted += contribution*mark[:,donors[:,(k+1)%(d-1)]]
    out[:,:,2,1] = x*shifted
    out[:,:,:,2] = ((x.sum(axis=1,keepdims=True)-x)/(d-1))[:,:,None]
    out[:,:,0,3] = act(a-np.diag(np.diag(a)))
    out[:,:,1,3] = out[:,:,0,0]
    out[:,:,2,3] = x*w[2].sum(axis=1)
    out[:,:,:,4] = x[:,:,None]
    return out
