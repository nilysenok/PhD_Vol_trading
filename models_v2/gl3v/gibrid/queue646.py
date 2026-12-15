"""К649. Directed interaction of disjoint slots with identical participants."""
import numpy as np
from .queue645 import (CHANNELS, MODES, MODELS, RULES, PAIRS, BITS, PARENTS,
    admissible, panel_data, split, masks, ready, sample, merged, prepare, apply,
    project as symmetric)


def graph(raw):
    ok = np.isfinite(raw)
    r = np.where(ok,raw,0.)
    power = np.sqrt((r*r).sum(axis=2,keepdims=True))
    z = np.sqrt(51.)*r/np.where(power>0.,power,1.)
    same = ok[:,:,:50:2]&ok[:,:,1:50:2]

    def directed(x,y):
        return np.einsum('tik,tjk->ij',x[:,:,:50:2]*same,y[:,:,1:50:2]*same)

    ones = np.ones_like(r)
    active = (r!=0.).astype(float)
    counts = directed(ones,ones)
    net = np.stack((directed(np.sign(r),np.sign(r)),directed(abs(z),abs(z)),
        directed(np.maximum(-z,0.),np.maximum(z,0.)),directed(active,active)))/(counts+25.)
    net[:,np.arange(17),np.arange(17)] = 0.
    return net


def parts(m):
    transpose = m.swapaxes(-1,-2)
    e = symmetric((m+transpose)*.5)
    k = (m-transpose)*.5
    q = k.sum(axis=-1)
    f = k-(q[...,None]-q[...,None,:])/m.shape[-1]
    if any(abs((e+f).sum(axis=i)).max(initial=0.)>1.e-10 for i in (-1,-2)):
        raise ArithmeticError('marginal')
    return e,f


def family(net):
    sym,flow = parts(net)
    e,f = sym[:3],flow[:3]
    w = e+f
    u = np.broadcast_to(sym[3]+flow[3],w.shape)
    c = np.stack([net[0],net[1],w[2]])
    maps = np.stack([w,e+np.roll(f,(-1,-1),axis=(1,2)),e,e-f,u,c],axis=1)
    norm = np.sqrt((maps**2).sum(axis=(2,3)))
    norm[:,1:4] = norm[:,:1]
    maps[norm<=1.e-12] = 0.
    return maps,np.where(norm<=1.e-12,0.,norm)


def cross(w,x,y):
    # Same reduction order under prefix truncation.
    return np.einsum('tij,mij->tm',x[:,:,None]*y[:,None,:],w)


def evaluate(net,raw):
    mask = masks(raw)
    x = np.zeros((*mask.shape[:2],62))
    x[:,:,:25] = mask
    x[:,:,25] = (mask>0).sum(axis=2)
    num,den = np.zeros((2,len(raw),17,3,6))
    t,i,k = np.where(mask>0)
    codes = mask[t,i,k]
    order = np.argsort(codes,kind='stable')
    keys,starts = np.unique(codes[order],return_index=True)
    for code,lo,hi in zip(keys,starts,np.r_[starts[1:],len(order)]):
        a = order[lo:hi]
        ids = np.flatnonzero(code&BITS)
        w,norm = family(net[:,ids][:,:,ids])
        pair = np.stack([raw[t[a,None],ids[None,:],2*k[a,None]+q] for q in (0,1)],axis=1)
        left,right = pair[:,0],pair[:,1]
        value = np.stack([cross(w[0],left,right),cross(w[1],abs(left),abs(right)),
            cross(w[2],np.maximum(-left,0.),np.maximum(right,0.))],axis=1)
        value[:,2,5] = cross(w[2,5:],np.maximum(-right,0.),np.maximum(left,0.))[:,0]
        energy = .5*(pair*pair).sum(axis=(1,2))
        np.add.at(num,(t[a],i[a]),value)
        np.add.at(den,(t[a],i[a]),energy[:,None,None]*norm)
    out = num/np.where(den>0.,den,1.)
    if not np.isfinite(out).all() or abs(out).max(initial=0.)>1.+1.e-10:
        raise ArithmeticError('norm')
    np.testing.assert_allclose(out[...,0]+out[...,3],2.*out[...,2],atol=1.e-10,rtol=0.)
    x[:,:,26:] = np.concatenate([out,den>0.],axis=3).reshape(len(x),17,36)
    return x


def signals(axis,raw,days,cut):
    if (axis[1:]<=axis[:-1]).any() or cut>days[0]:
        raise ValueError('calendar')
    ids = axis.searchsorted(days)-1
    stamps = np.full(len(days),np.datetime64('NaT','D'))
    arr = np.full((len(days),17,51),np.nan)
    use = ids>=0
    stamps[use] = axis[ids[use]]
    arr[use] = raw[ids[use]]
    if np.any(stamps>=days):
        raise ValueError('stamp')
    net = graph(raw[:axis.searchsorted(cut)])
    return evaluate(net,arr),stamps,net


def contrast(data,j,mode):
    ix,n,center,*_ = prepare(data,j,mode)
    use = ready(data[4],j)
    return data[4][use,ix]-center[data[2][use]]


def cosine(u,v):
    a,b = np.sqrt((u*u).sum()),np.sqrt((v*v).sum())
    return abs((u*v).sum())/(a*b) if min(a,b)>1.e-12 else 1.
