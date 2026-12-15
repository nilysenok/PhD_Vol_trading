"""K719. Joint sets of forward and backward terminal transitions."""
from itertools import product
from hashlib import sha256
import numpy as np

CHANNELS='SVA'


def event(u,d,h,l,e,f):
    return int(32*(u>=8)+16*(d>=8)+8*e+4*f+3*(h and l))


def categories(q,p):
    def bits(a,b):
        return (int(a>b),int(b>a),int(a>2*b),int(b>2*a),int(a>4*b),int(b>4*a))
    def candidates(t):
        values={0}
        for r in (1,2,4):
            for a in (t//r,t*r):
                values.update((a,a+1))
        return values
    q,p=int(q),int(p)
    if min(q,p)>=0:
        return {bits(q,p)}
    if max(q,p)<0:
        return {bits(a,b) for a,b in product(range(6),repeat=2)}
    if q<0:
        return {bits(a,p) for a in candidates(p)}
    return {bits(q,b) for b in candidates(q)}


def possibilities(q,p):
    known=(q>=0)&(p>=0)
    a,b=q[known],p[known]
    start=(int((a>b).sum()),int((b>a).sum()),int((a>2*b).any()),
           int((b>2*a).any()),int((a>4*b).any()),int((b>4*a).any()))
    states={start}
    for a0,b0 in zip(q[~known],p[~known]):
        choices=categories(a0,b0)
        states={(min(8,u+up),min(8,d+down),h|hi,l|lo,e|ext,f|fall)
                for u,d,h,l,e,f in states for up,down,hi,lo,ext,fall in choices}
    return sum(1<<j for j in {event(*s) for s in states})


def encode(q,p):
    if q.shape!=p.shape or q.shape[1]!=16:
        raise ValueError('roster')
    missing=(q<0)|(p<0)
    full=~missing.any(1)
    a,b=q[full],p[full]
    code=(32*((a>b).sum(1)>=8)+16*((b>a).sum(1)>=8)+8*(a>4*b).any(1)
          +4*(b>4*a).any(1)+3*((a>2*b).any(1)&(b>2*a).any(1)))
    mask=np.zeros(len(q),dtype='<u8')
    mask[full]=np.left_shift(np.uint64(1),code.astype('uint64'))
    for i in np.flatnonzero(~full):
        mask[i]=possibilities(q[i],p[i])
    return mask,dict(pairs=len(q),full=full.sum(),partial=(~full).sum(),
                     only_w=((p<0)&(q>=0)).sum(),only_v=((q<0)&(p>=0)).sum(),
                     both=((q<0)&(p<0)).sum(),zero_zero=((p==0)&(q==0)).sum(),
                     zero_up=((p==0)&(q>0)).sum(),zero_down=((p>0)&(q==0)).sum(),
                     sha256=sha256(mask.tobytes()).hexdigest())


def prior_dates(raw,axis,s,v,h):
    w=np.full_like(v,np.datetime64('NaT','D'))
    for i,row in enumerate(raw.T):
        clock=axis[row!=-1]
        ok=~np.isnat(v[:,i])
        pos=clock.searchsorted(v[ok,i])
        if ((pos<h).any() or not np.array_equal(clock[pos],v[ok,i])
            or not np.array_equal(clock[pos-h],s[ok])):
            raise ValueError('target')
        w[ok,i]=clock[pos-1]
    if (w<s[:,None]).any() or (w>=v).any():
        raise ValueError('label order')
    return w


def panel_masks(names,raw,axis,s,v,h):
    w=prior_dates(raw,axis,s,v,h)
    fields=[]
    masks=np.zeros(v.shape,dtype='<u8')
    for i,name in enumerate(names):
        ok=~np.isnat(v[:,i])
        donors=np.arange(17)!=i
        q=raw[axis.searchsorted(v[ok,i])][:,donors]
        p=raw[axis.searchsorted(w[ok,i])][:,donors]
        masks[ok,i],stats=encode(q,p)
        fields.append(dict(ticker=name,**stats))
    return masks,fields


def lookup(mask):
    words=[k for k in range(64) if int(mask)&(1<<k)]
    ans=[]
    for j in (4,2,0):
        pairs={(k>>j)&3 for k in words}
        if j==0 and not pairs<={0,3}:
            raise ValueError('symmetry')
        ans.append(sum(1<<i for i in pairs))
    return ans


def project(masks):
    values,index=np.unique(masks.ravel(),return_inverse=True)
    table=np.array([lookup(v) for v in values],dtype='i8')
    return table[index].reshape(masks.shape+(3,))


def endpoints(channel):
    table=np.zeros((16,4),dtype='i8')
    for j in range(1,16):
        a,b=zip(*((u//2,u%2) for u in range(4) if j&(1<<u)))
        vals=[(i-k,i+k) if channel!='A' else (i,i) for i,k in zip(a,b)]
        lo,hi=np.min(vals,axis=0),np.max(vals,axis=0)
        table[j]=lo[0],hi[0],lo[1],hi[1]
    return table


RANGES={ch:endpoints(ch) for ch in CHANNELS}


def contrast(ch,x,j,masks):
    if not ((j>0)&(j<16)&(x<=2)).all():
        raise ValueError('classes')
    freq=np.bincount(16*x+j,minlength=48).reshape(3,16)
    record={'x%dj%d'%(a,b):freq[a,b] for a in range(3) for b in range(1,16)}
    counts=freq.sum(1)
    margins=freq@RANGES[ch]
    shift=2*(2-CHANNELS.index(ch))
    for code in np.unique(masks):
        use=masks==code
        states=[(k>>shift)&3 for k in range(64) if int(code)&(1<<k)]
        vals=[u//2-u%2 if ch!='A' else u//2 for u in states]
        if not np.all(RANGES[ch][j[use],:2]==[min(vals),max(vals)]):
            raise ValueError('coupling')
    for i,kind in enumerate('de'):
        a,b=2*i,2*i+1
        den=counts[0]*counts[1]
        left=margins[1,a]*counts[0]-margins[0,b]*counts[1]
        right=margins[1,b]*counts[0]-margins[0,a]*counts[1]
        record[kind+'lo']=left/den if den else None
        record[kind+'hi']=right/den if den else None
        record[kind+'sign']=int(left>0)-int(right<0) if den else None
    return dict(pairs=len(j),**record)


def support(key,names,v,x,j,ask):
    ok=(~np.isnat(v))&(x<2)&np.isin(j,[1,2,4,8])
    counts=dict(origins=ok.any(1).sum(),pooled=len(np.unique(v[ok])))
    for state in [0,1]:
        event=([1,8] if key['channel']=='A' else [2,4])[state]
        counts['x'+str(state)]=len(np.unique(v[ok&(x==state)]))
        counts['d'+str(state)]=len(np.unique(v[ok&(j==event)]))
    ready=min(counts.values())>=2 and min(counts['origins'],counts['pooled'])>=22
    for i,name in enumerate(names):
        n=ok[:,i].sum()
        live=(ask[:,i]<2).sum()
        yield dict(**key,ticker=name,pairs=n,usable=live,**counts,active=int(ready and n>0 and live>0))
