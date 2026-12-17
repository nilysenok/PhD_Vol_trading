"""Pure exact inner-causal objective evaluator; no optimizer or source adapter."""
import numpy as np


def project(theta,k):
    out=np.asarray(theta,float).copy()
    if out.shape!=(k+5,) or not np.isfinite(out).all():raise ValueError('THETA_SCHEMA')
    out=np.maximum(out,0.);out[k+1]=np.clip(theta[k+1],1.,2.)
    return out


def kkt_mapping(theta,gradient,k):
    """Unit-step projected gradient, zero iff box KKT holds; not a minimum proof."""
    theta=np.asarray(theta,float);gradient=np.asarray(gradient,float)
    if gradient.shape!=theta.shape or not np.isfinite(gradient).all():raise ValueError('GRADIENT_SCHEMA')
    if not np.array_equal(theta,project(theta,k)):raise ValueError('OUTSIDE_DOMAIN')
    return theta-project(theta-gradient,k)


def evaluate(rows,task,cut,theta,*,anchor_mass,l1,l2,lp,center,p_center,time_unit):
    """All rows are supplied fake/qualified snapshots. Receipt stamps: 2*day+phase.

    phase=0 is I09, phase=1 LATE. Scales are inner-origin snapshots independent
    of theta; scale0 is a declared no-information coordinate, not a floor.
    Only eligible ratio cells are accessed. cohort includes branch/version tags.
    """
    names=np.asarray(rows['name']);hs=np.asarray(rows['h']);origin=np.asarray(rows['origin'])
    target=np.asarray(rows['target']);receipt=np.asarray(rows['receipt']);cohort=np.asarray(rows['cohort'])
    known=np.asarray(rows['known']);x=np.asarray(rows['context'],float);scales=np.asarray(rows['scale'],float)
    n,k=x.shape
    if type(cut) is not int or any(v.dtype.kind not in 'iu' for v in (origin,target,receipt)):raise ValueError('CLOCK_SCHEMA')
    if any(v.shape!=(n,) for v in (names,hs,origin,target,receipt,cohort,known)) or scales.shape!=x.shape:raise ValueError('ROW_SCHEMA')
    if known.dtype!=bool or not np.isfinite(x[known]).all() or not np.isfinite(scales[known]).all() or (scales[known]<0).any():raise ValueError('CONTEXT_SCHEMA')
    if np.any(known&((target<=origin)|(receipt<2*target+1))):raise ValueError('ISSUE_RECEIPT_CLOCK')
    theta=np.asarray(theta,float)
    if not np.array_equal(theta,project(theta,k)):raise ValueError('OUTSIDE_DOMAIN')
    center=np.asarray(center,float)
    if center.shape!=(k+4,) or not np.isfinite(center).all():raise ValueError('PRIOR_SCHEMA')
    if not (anchor_mass>0 and l1>0 and l2>0 and lp>=0 and time_unit>0 and 1<=p_center<=2):raise ValueError('PRIOR_DOMAIN')
    if not np.isfinite([anchor_mass,l1,l2,lp,time_unit,p_center]).all():raise ValueError('FINITE_PRIOR')
    a=theta[:k];decay,power=theta[k:k+2];multipliers=np.r_[1.,theta[k+2:]]
    take=np.flatnonzero(known&(names==task[0])&(hs==task[1])&(target<cut)&(receipt<2*cut))
    if not len(take):raise ValueError('EMPTY_TASK_COLD_NO_FIT')
    gradient=np.zeros(k+5);loss=0.;means=[];counts=[]
    for b in take:
        q=np.flatnonzero(known&(cohort==cohort[b])&(origin<origin[b])&(target<origin[b])&(receipt<=2*origin[b]+1))
        ratio=np.asarray([rows['ratio'][j] for j in q],float);response=float(rows['ratio'][b])
        if not (np.isfinite(ratio).all() and (ratio>0).all() and np.isfinite(response) and response>0):raise ValueError('ELIGIBLE_POSITIVE_RATIO')
        u=np.abs(np.divide(x[q]-x[b],scales[b],out=np.zeros((len(q),k)),where=scales[b]>0))
        z=u**power;logu=np.zeros_like(u);np.log(u,out=logu,where=u>0)
        age=(origin[b]-target[q])/time_unit
        kernel=np.exp(-decay*age-np.einsum('ik,k->i',z,a,optimize=False))
        group=2*(names[q]!=names[b]).astype(int)+(hs[q]!=hs[b]).astype(int)
        weight=kernel*multipliers[group];den=anchor_mass+weight.sum()
        mean=(anchor_mass+np.dot(weight,ratio))/den
        derivative=np.zeros((len(q),k+5));derivative[:,:k]=-weight[:,None]*z
        derivative[:,k]=-weight*age;derivative[:,k+1]=-weight*(np.einsum('ik,k->i',z*logu,a,optimize=False))
        for g in range(1,4):derivative[:,k+1+g]=kernel*(group==g)
        dmean=np.einsum('ik,i->k',derivative,ratio-mean,optimize=False)/den
        loss+=response/mean+np.log(mean);gradient+=(mean-response)/(mean*mean)*dmean
        means.append(mean);counts.append(len(q))
    free=np.r_[theta[:k+1],theta[k+2:]];delta=free-center
    penalty=l1*a.sum()+l2*np.dot(delta,delta)+lp*(power-p_center)**2
    gradient/=len(take);gradient[:k]+=l1
    ix=np.r_[np.arange(k+1),np.arange(k+2,k+5)];gradient[ix]+=2*l2*delta
    gradient[k+1]+=2*lp*(power-p_center)
    return dict(objective=float(loss/len(take)+penalty),gradient=gradient,
        means=np.array(means),take=take,inner_counts=np.array(counts),pairs=sum(counts),
        kkt=kkt_mapping(theta,gradient,k),optimizer_run=False,source_adapter=False)
