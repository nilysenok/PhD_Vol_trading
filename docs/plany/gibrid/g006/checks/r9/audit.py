"""R9 independent finite-source coding audit. No forecasting imports."""
from pathlib import Path
import math
import sys
import hashlib
import subprocess
from decimal import Decimal,localcontext
from fractions import Fraction
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
RES=HERE.parents[1]/'reserve'
sys.path.insert(0,str(HERE.parent/'r1'))
D=.310
PAD=1e-9
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def sources():
    import geometry
    assert (HERE/'PASS_SYNTHETIC.txt').read_text().strip().endswith('PASS R9 synthetic')
    card=RES/'R9.md'
    assert card.read_bytes()==subprocess.check_output(['git','show','c6b68beac:'+str(card.relative_to(geometry.ROOT))],cwd=geometry.ROOT)
    geometry.APPROVED=True
    p,F,meta=geometry.read()
    inventory=pd.read_csv(RES/'inventory.csv')
    roster=pd.read_csv(RES/'r1'/'roster.csv').set_index('pravilo',verify_integrity=True)
    ix=pd.Index(meta.pravilo).get_indexer(inventory.pravilo)
    assert sorted(ix)==list(range(1053))
    F=np.ascontiguousarray(F[:,ix])
    for j,key in enumerate(inventory.pravilo):
        assert digest(F[:,j].astype('<f8'))==roster.loc[key,'digest']
    assert p.date.dt.year.eq(2019).all() and len(roster)==1053
    assert len(p)==4284 and F.shape==(4284,1053)
    print('PASS 1053 x 4284 sorted keys, R1 roster and SHA chain')
    return F,p.rv.to_numpy(),p.ticker.to_numpy()


def actions(f,kind):
    n,k=f.shape
    if kind=='index':return np.tile(np.arange(k,dtype='<i4'),(n,1))
    ranks=np.argsort(f,kind='stable',axis=1).astype('<i4')
    if kind=='rank':return ranks
    assert kind=='grid' and k>1
    out=ranks.copy()
    for i,perm in enumerate(ranks):
        sorted_f=f[i,perm]
        first=perm[np.r_[True,sorted_f[1:]!=sorted_f[:-1]]]
        x=f[i,first]
        if len(x)==1:out[i,:]=first[0];continue
        L=np.log(x);targets=np.linspace(L[0],L[-1],num=k)
        mids=(L[:-1]+L[1:])*.5
        col=np.searchsorted(mids,targets,side='left')
        # Verify near-midpoint projections with higher precision, including plateaus.
        delta=np.minimum(abs(targets-mids[np.maximum(col-1,0)]),abs(targets-mids[np.minimum(col,len(mids)-1)]))
        for j in np.flatnonzero(delta<2.e-12):
            if j==0:col[j]=0;continue
            if j==k-1:col[j]=len(x)-1;continue
            with localcontext() as ctx:
                ctx.prec=55
                a,b=(Decimal(float(v)).ln() for v in x[[0,-1]])
                t=2*((k-1-j)*a+j*b)
                lo,hi=0,len(x)-1
                while lo<hi:
                    m=(lo+hi)//2
                    h=(k-1)*(Decimal(float(x[m])).ln()+Decimal(float(x[m+1])).ln())
                    upper=t>h
                    if abs(t-h)<Decimal('1e-40'):
                        A,B,U,V=map(lambda z:Fraction(float(z)),[x[0],x[-1],x[m],x[m+1]])
                        upper=(B/A)**(2*int(j))>(U*V/(A*A))**(k-1)
                    if upper:lo=m+1
                    else:hi=m
                col[j]=lo
        out[i]=first[col]
    return out


def loss_table(f,y,kind):
    action=actions(f,kind)
    z=y[:,None]/np.take_along_axis(f,action,axis=1)
    loss=z-np.log(z)-1
    assert np.isfinite(loss).all()
    return action,loss


def groupings(labels,mode):
    names,ix=np.unique(labels,return_inverse=True)
    w=1/(len(names)*np.bincount(ix)[ix])
    if mode=='all':ix=np.zeros_like(ix)
    return w,ix


def partition(L,w,ix):
    groups=[]
    for g in np.unique(ix):
        ids=np.flatnonzero(ix==g)
        assert ids[-1]-ids[0]+1==len(ids)
        sl=slice(ids[0],ids[-1]+1)
        mass=math.fsum(w[sl])
        groups.append((sl,w[sl]/mass,mass))
    return groups


def baseline(L,w,groups):
    first=L.argmin(axis=1)
    b=math.fsum(w*L.min(axis=1))
    const=[];upper=0.;c=0.
    for sl,p,mass in groups:
        means=np.einsum('i,ij->j',p,L[sl])
        const.append(int(means.argmin()))
        c+=mass*means.min()
        q=np.bincount(first[sl],weights=p)
        q=q[q>0];upper-=mass*np.sum(q*np.log2(q))
    return first,np.array(const),b,c,upper


def evaluate(L,w,groups,s,q,updates,loga=None):
    k=L.shape[1];floor=L.min(axis=1)
    a=np.empty_like(w)
    expected=info=0.
    extreme=[];new=[]
    for g,(sl,p,mass) in enumerate(groups):
        x=L[sl]-floor[sl,None]
        K=np.exp2(-s*x)
        cur=q[g].copy()
        assert np.all(cur>0) and abs(cur.sum()-1)<2e-12
        for step in range(updates+1):
            Z=np.einsum('ij,j->i',K,cur)
            assert np.min(Z)>0
            mult=np.einsum('ij,i->j',K,p/Z)
            marginal=cur*mult
            if step<updates:
                cur=np.maximum(marginal,1e-15)
                cur/=cur.sum()
        assert abs(marginal.sum()-1)<1e-11
        new.append(cur)
        # Decompose mutual information as -s(E[L]-b) - E log Z - KL(marginal || q).
        bump=np.einsum('ij,i,j->',K*x,p/Z,cur)
        expected+=mass*(bump+np.dot(p,floor[sl]))
        keep=marginal>0
        info+=mass*(-s*bump-np.dot(p,np.log2(Z))-np.dot(marginal[keep],np.log2(mult[keep])))
        if loga is None:
            a[sl]=s*floor[sl]-np.log2(Z)-math.log2(max(1.,mult.max()))-PAD
        else:a[sl]=loga[sl]
        lhs=np.einsum('ij,i->j',K,p*np.exp2(a[sl]-s*floor[sl]))
        assert lhs.max()<=1-1.e-10
        extreme.append(lhs.max())
    return expected,info,np.array(new),a,np.array(extreme)


def search(L,w,ix,D=D):
    groups=partition(L,w,ix)
    first,constant,b,c,oracle=baseline(L,w,groups)
    meta=dict(b=b,c=c,D=D,lower=0.,upper=oracle+PAD,best_lower=-2,best_upper=-1)
    if c<=D:return dict(meta,upper=0.,status='constant'),{},[]
    if b>D:return dict(meta,status='impossible',lower=np.inf,upper=np.inf),{},[]
    if b==D:return dict(meta,status='boundary'),{},[]
    q=np.full((len(groups),L.shape[1]),1/L.shape[1])
    cert={name:[] for name in ['s','q','loga','max_lhs']}
    steps=[]
    s=1.;cut=None
    for step in range(35):
        loss,info,q,a,extreme=evaluate(L,w,groups,s,q,32)
        feasible=loss<=D-1e-8
        dual=math.fsum(w*a)-s*D
        if dual-PAD>meta['lower']:meta.update(lower=dual-PAD,best_lower=step)
        if feasible and info+PAD<meta['upper']:meta.update(upper=info+PAD,best_upper=step)
        assert meta['upper']>=meta['lower']
        steps.append(dict(step=step,s=s,loss=loss,info=info,dual=dual,max_lhs=extreme.max(),feasible=feasible,
                          lower=meta['lower'],upper=meta['upper']))
        for key,v in zip(cert,[s,q,a,extreme]):cert[key].append(v)
        if cut is None:
            if not feasible:
                if step==16:break
                s*=2;continue
            cut=step;lo=0.;hi=s
        else:
            if feasible:hi=s
            else:lo=s
        if step==cut+18:break
        s=(lo+hi)/2
    cert.update(first=first,constant=constant)
    return dict(meta,status='interior',gap=meta['upper']-meta['lower'],oracle=oracle),cert,steps


def run():
    F,y,labels=sources()
    matrices=[];records=[];trace=[]
    for kind in ('index','rank','grid'):
        act,L=loss_table(F,y,kind)
        matrices.append(dict(decoder=kind,index=digest(act),loss=digest(L)))
        pd.DataFrame(matrices).to_csv(HERE/'matrix.csv',index=False)
        print(matrices[-1],flush=True)
        for mode in ('all','ticker'):
            w,ix=groupings(labels,mode)
            meta,cert,steps=search(L,w,ix)
            assert meta['status']=='interior'
            records.append(dict(decoder=kind,mode=mode,**meta))
            trace.extend(dict(decoder=kind,mode=mode,**row) for row in steps)
            print(kind,mode,meta,flush=True)
            np.savez(HERE/f'{kind}_{mode}.npz',**cert)
            pd.DataFrame(records).to_csv(HERE/'summary.csv',index=False)
            pd.DataFrame(trace).to_csv(HERE/'trace.csv',index=False)


if __name__=='__main__':run()
