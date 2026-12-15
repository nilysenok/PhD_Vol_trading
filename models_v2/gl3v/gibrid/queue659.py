"""K662. A shared descent direction on disjoint target-day histories."""
import numpy as np
from . import queue657 as joint
from .queue657 import H,N,features,sample,merge,design,PARENTS,admissible
from .queue645 import split

CHANNELS='SVA'
MODES=('F0',)+tuple(k+m for k in CHANNELS for m in 'REDKLU')


def segment(a,b):
    v=a-b
    d=np.sum(v*v)
    z=.5 if d<=1.e-28 else np.clip(-np.sum(v*b)/d,0.,1.)
    m=b+z*v
    margin=min(np.sum(a*m),np.sum(b*m))
    sq=np.sum(m*m)
    if margin+1.e-12*(1.+np.sum(a*a+b*b))<sq:
        raise ArithmeticError('projection')
    return m,dict(alpha=z,tied=int(d<=1.e-28),margin=margin,sq=sq,gap=margin-sq)


def cube(data):
    k,i,s,v,e,x,p,Nday=data
    days,d=np.unique(v,return_inverse=True)
    job=17*k+i
    ids=np.full((51,len(days)),-1,dtype=int)
    ids[job,d]=np.arange(len(v))
    if (ids>=0).sum()!=len(v):
        raise ValueError('duplicate task and label date')
    # A positive pair of binary64 levels preserves the sign of their ratio around 1.
    return days,ids,np.sign(x[:,2]),design(x,'R'),e


def pairs(cubes,j,key):
    days,ids,state,x,e=cubes
    valid=np.flatnonzero(ids[j]>=0)
    own=ids[j,valid]
    if key=='S':
        peer=own[:,None]
    elif key=='V':
        peer=ids[np.arange(51)%17==j%17][:,valid].T
        peer=np.where(peer==own[:,None],-1,peer)
    elif key=='A':
        peer=ids[np.arange(51)//17==j//17][:,valid].T
        peer=np.where((peer==own[:,None])|(state[peer]!=state[own,None]),-1,peer)
    else:
        raise ValueError('mechanism')
    halves=[]
    for part in np.split(np.arange(len(own)),[len(own)//2]):
        ok=peer[part]>=0
        keep=ok.any(axis=1)
        ix=part[keep]
        q=peer[ix]
        i,k=np.nonzero(q>=0)
        weights=1./(np.sum(q>=0,axis=1)[i]*len(ix))
        halves.append((len(part),days[valid[ix]],own[ix],q[i,k],weights))
    return halves


def compute(cubes,j,key,score):
    halves=pairs(cubes,j,key)
    old,new=halves
    n=min(len(old[1]),len(new[1]))
    x,e=cubes[3:]
    info=dict(N=n,t=0.,reason='insufficient' if n<2 else 'ready')
    for prefix,(all_n,v,own,peer,p) in zip(('old','new'),halves):
        info[prefix+'Total']=all_n
        info[prefix+'N']=len(v)
        info[prefix+'First']=str(v[0]) if len(v) else 'NaT'
        info[prefix+'Last']=str(v[-1]) if len(v) else 'NaT'
        info[prefix+'Rows']=len(peer)
    wts,vec,ab={},{},[]
    for (name,side),(_,v,own,peer,p) in zip([('a','u'),('w','b')],halves):
        wts[name]=(peer,p)
        wts[side]=(own,np.ones(len(own))/max(len(own),1))
    for k,(rows,p) in wts.items():
        vec[k]=np.sum((p*e[rows])[:,None]*x[rows],axis=0)
        info.update({k+str(l):v for l,v in enumerate(vec[k])})
        info['abs'+k]=np.sum(p*abs(e[rows]))
        info['mass'+k]=p.sum()
        ab.append(info['abs'+k])
    if n>=2:
        if old[1][-1]>=new[1][0]:
            raise ValueError('overlap')
        info['t']=1./(5*(1.+22./n+max(ab)))
    t=info['t']
    a,b,u,w=[vec[k] for k in 'abuw']
    co={'D':a if key=='S' else (a+b)/2.,'L':b}
    for mode,l,r in [('R',a,b),('E',(a+w)/2.,(u+b)/2.),
                     ('K',a*(np.arange(15)==0),b*(np.arange(15)==0))]:
        co[mode],extra=segment(l,r)
        info.update({k+mode:v for k,v in extra.items()})
    lower=t*(1.-25.*t/32.)*info['sqR']
    info['lower']=lower
    if score:
        for name in 'ab':
            rows,p=wts[name]
            d=-t*np.einsum('ij,j->i',x[rows],co['R'])
            gain=np.sum(p*(np.log1p(d)-(1.+e[rows])*d))
            if gain+1.e-12*(1.+np.sum(a*a+b*b))<lower or (abs(d)>.200000000001).any():
                raise ArithmeticError('empirical bound')
            info['gain'+name]=gain
    return {m:t*z for m,z in co.items()},info


def fit(history,cut,score=True):
    data=merge(history,cut)
    coeff={m:np.zeros((51,15)) for m in MODES}
    info=dict(active=0,N=0,base_t=0.)
    moments=[]
    base,old,_=joint.fit(history,cut,False)
    info.update(N=old['N'],base_t=old['t'])
    coeff['F0']=old['t']*base['R']
    ready=old['t']>0.
    if ready:
        cubes=cube(data)
    for key in CHANNELS:
        for j in range(51):
            row=dict(index=j%17,h=H[j//17],signal=key,reason='cold',N=0,t=0.)
            if ready:
                co,extra=compute(cubes,j,key,score)
                row.update(extra)
                for m,vec in co.items():
                    coeff[key+m][j]=vec
            moments.append(row)
        coeff[key+'U']=np.roll(coeff[key+'R'].reshape(3,17,15),-1,axis=1).reshape(51,15)
    if ready:
        k,i,_,_,_,x,p,_=data
        feat=design(x,'R')
        series={m:np.einsum('ij,ij->i',feat,v[17*k+i]) for m,v in coeff.items()}
        good=all(r['N']>=2 for r in moments)
        for m,item in series.items():
            info['rms'+m]=np.sqrt(np.sum(p*item*item))
        for key in CHANNELS:
            ref=key+'R'
            good &= info['rms'+ref]>1.e-12
            for m in ['F0']+[key+j for j in 'EDKLU']:
                div=info['rms'+m]*info['rms'+ref]
                c=np.sum(p*series[ref]*series[m])/div if div else 0.
                info['check'+key+m]=c
                good &= abs(c)<1.-1.e-12
        info['active']=int(good)
    return coeff,info,moments


def apply(raw,base,coeff):
    result={h:dict(base[h]) for h in H}
    parts={}
    x=design(raw,'R')
    for m in MODES:
        d=-np.sum(coeff[m].reshape(3,1,17,15)*x,axis=-1)
        if not np.isfinite(d).all() or np.max(abs(d))>.200000000001:
            raise ValueError('bound on Q')
        parts[m]=d
        for j,h in enumerate(H):
            result[h][m]=base[h]['XP']/(1.+d[j])
    return result,parts


def transport(y,pred,parts,names,j,key):
    ok=y>0.
    e=np.where(ok,y/pred['XP']-1.,0.)
    w=ok/(17.*ok.sum(axis=0))
    val=[]
    for mode in 'RE':
        d=parts[key+mode][j]
        val.extend(((-w*e*d).sum(axis=0),(w*(d-np.log1p(d))).sum(axis=0)))
    for name,l,c,a,b in zip(names,*val):
        yield dict(signal=key+'R',ticker=name,linear=l,cost=c,linearE=a,costE=b,
                   gain=l-c,gainE=a-b)
