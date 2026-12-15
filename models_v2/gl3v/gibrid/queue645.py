"""К648. The part of a donor graph that cannot be attributed to individual nodes."""
import numpy as np
from .queue636 import PARENTS,admissible,panel_data
from .queue639 import solve
from .queue640 import split as decompose

CHANNELS = 'SVA'
MODES = 'RLEGUC'
MODELS = tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGUC']]
BITS = 1 << np.arange(17)


def split(y,pred):
    aliases = dict(XP=pred['XP'])
    for k,j in zip(CHANNELS,'HAD'):
        aliases[j+'R'] = pred[k+'R']
    for k,row in zip(CHANNELS,decompose(y,aliases)):
        yield dict(row,signal=k+'R')


def graph(raw):
    def gram(x):
        return np.einsum('tik,tjk->ij',x,x)
    ok = np.isfinite(raw)
    n = gram(ok.astype(float))
    r = np.where(ok,raw,0.)
    power = np.sqrt((r*r).sum(axis=2,keepdims=True))
    z = np.sqrt(51.)*r/np.where(power>0.,power,1.)
    maps = np.stack((gram(np.sign(r)),gram(abs(z)),
                     gram(np.minimum(z,0.))-gram(np.maximum(z,0.))))/(n+51.)
    result = np.concatenate([maps,n[None]/max(1,51*len(raw))])
    result[:,np.arange(17),np.arange(17)] = 0.
    return result


def project(m):
    n = m.shape[-1]
    row = m.sum(axis=-1)
    a = (m-(row[...,None,:]+row[...,None])/(n-2)
         +row.sum(axis=-1)[...,None,None]/((n-1)*(n-2)))
    a[...,np.arange(n),np.arange(n)] = 0.
    if abs(a.sum(axis=-1)).max(initial=0.)>1.e-10:
        raise ArithmeticError('row')
    return a


def family(net):
    # Input masks have already removed the recipient and all incomplete pairs.
    m = net[:3]
    a = project(m)
    beta = m.sum(axis=-1)/(m.shape[-1]-1)
    factor = beta[:,:,None]*beta[:,None,:]
    j = np.arange(m.shape[-1])
    factor[:,j,j] = 0.
    cover = np.broadcast_to(project(net[3]),m.shape)
    all_maps = np.stack((a,np.roll(a,(-1,-1),axis=(1,2)),m-a,m,cover,project(factor)),axis=1)
    norm = np.sqrt((all_maps**2).sum(axis=(2,3)))
    all_maps[norm<=1.e-12] = 0.
    return all_maps,np.where(norm<=1.e-12,0.,norm)


def masks(raw):
    complete = np.isfinite(raw[:,:,:50:2])&np.isfinite(raw[:,:,1:50:2])
    bits = complete*BITS[None,:,None]
    return np.where(complete.sum(axis=1,keepdims=True)-complete>=8,
                    bits.sum(axis=1,keepdims=True)-bits,0)


def quadratic(w,values):
    out = np.empty((len(values),len(w)))
    for i in range(0,len(values),2048):
        v = values[i:i+2048]
        pair = np.einsum('tki,tkj->tij',v,v)
        out[i:i+2048] = np.einsum('tij,mij->tm',pair,w)
    return out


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
        value = np.stack((quadratic(w[0],pair),quadratic(w[1],abs(pair)),
            quadratic(w[2],np.minimum(pair,0.))-quadratic(w[2],np.maximum(pair,0.))),axis=1)
        energy = (pair*pair).sum(axis=(1,2))
        np.add.at(num,(t[a],i[a]),value)
        np.add.at(den,(t[a],i[a]),energy[:,None,None]*norm)
    out = num/np.where(den>0.,den,1.)
    if not np.isfinite(out).all() or abs(out).max(initial=0.)>1.+1.e-10:
        raise ArithmeticError('norm')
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


def ready(x,j):
    return x[...,32+12*j:38+12*j].all(axis=-1)


def sample(names,days,x,y,v,xp=None):
    use = admissible(names,y,v)
    i,j = np.where(use)
    ratio = y[use]/xp[use] if xp is not None else np.zeros(len(i))
    return days[i],v[use],j,ratio,x[use]


def merged(archive,cut):
    if not archive:
        d = np.empty(0,'datetime64[D]')
        return d,d,np.empty(0,int),np.empty(0),np.empty((0,62))
    data = tuple(np.concatenate(t) for t in zip(*archive))
    s,v = data[:2]
    if (s>=v).any() or (v>=cut).any() or np.isnat(v).any():
        raise ValueError('maturity')
    return data


def prepare(data,j,mode):
    s,v,ids,r,x = data
    ix = 26+12*j+MODES.index(mode)
    use = ready(x,j)
    n = np.bincount(ids[use],minlength=17)
    center = np.bincount(ids[use],weights=x[use,ix],minlength=17)/np.maximum(n,1)
    vary = np.array([n[i]>1 and np.ptp(x[use&(ids==i),ix])>1.e-12 for i in range(17)])
    ok = use&vary[ids]
    day,row,count = np.unique(s[ok],return_inverse=True,return_counts=True)
    return ix,n,center,vary,ok,len(day),1./count[row]


def apply(archive,cut,x,base):
    data = merged(archive,cut)
    s,v,ids,r,past = data
    pred,params = dict(base),[]
    for j,key in enumerate(CHANNELS):
        measured = ready(x,j)
        observed = measured.sum(axis=0)
        for mode in MODES:
            rule = key+mode
            ix,n,center,vary,ok,dates,w = prepare(data,j,mode)
            b = np.zeros(x.shape[:2])
            scale = theta = kkt = 0.
            if dates>=22:
                z = past[ok,ix]-center[ids[ok]]
                scale = np.sqrt(np.sum(w*z*z)/w.sum())
                theta,_,kkt = solve(z/scale,r[ok],w)
                b = np.where(vary&measured,theta*((x[:,:,ix]-center)/scale),0.)
            capped = (abs(b)>.5).sum(axis=0)
            pred[rule] = base['XP']/(1.+np.clip(b,-.5,.5))
            for i in range(17):
                params.append(dict(rule=rule,index=i,n=int(n[i]),center=center[i],
                    days=dates,varying=int(vary[i]),scale=scale,theta=theta,
                    observed=observed[i],kkt=kkt,capped=capped[i],
                    changed=int((pred[rule][:,i]!=base['XP'][:,i]).sum()),
                    last=str(v.max()) if len(v) else ''))
    if tuple(pred)!=RULES or any(not (np.isfinite(z)&(z>0.)).all() for z in pred.values()):
        raise ArithmeticError('prediction')
    return pred,params
