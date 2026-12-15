"""K658. Exposure, incidence, mark mass and background on one measure."""
import numpy as np


PRIOR=np.array([.5,1.,.5])


def smooth(parent,moments,k=22.):
    n,event,mass,background=np.moveaxis(moments,-1,0)
    p,a,c=np.moveaxis(parent,-1,0)
    if (np.any((event>0.)!=(mass>0.)) or np.any(event>n+1.e-10)
            or not np.all(np.isfinite(moments)&(moments>=0.))):
        raise ValueError('inconsistent moments')
    result=np.stack(((event+k*p)/(n+k),(mass+k*p*a)/(event+k*p),
                     (background+k*c)/(n+k)),axis=-1)
    result=np.where((n==0.)[...,None],parent,result)
    new=result[...,0]*result[...,1]
    np.testing.assert_allclose(new,(mass+k*p*a)/(n+k),rtol=1.e-11,atol=1.e-12)
    np.testing.assert_allclose(new+result[...,2],(mass+background+k*(p*a+c))/(n+k),
                               rtol=1.e-11,atol=1.e-12)
    return result


def hierarchy(history):
    s,v,ids,state,other,parts=history
    personal=np.zeros((17,5,4))
    donor=np.zeros_like(personal)
    np.add.at(personal,(ids,state+1),parts)
    for i in range(17):
        take=ids!=i
        _,codes,counts=np.unique(v[take],return_inverse=True,return_counts=True)
        weights=parts[take]/counts[codes,None]
        np.add.at(donor[i],state[take]+1,weights)
        np.testing.assert_allclose(donor[i,1:,0].sum(),len(counts),atol=1.e-10)
    for m in (donor,personal):
        m[:,0]=m[:,1:].sum(axis=1)
    root=smooth(PRIOR,donor[:,0])
    g=smooth(root[:,None,:],donor)
    levels=dict(R=smooth(g,personal),G=g,U=smooth(PRIOR,personal),E=smooth(PRIOR,personal,2.))
    return personal,donor,root,levels


def factors(model,ids,z):
    p,a,c=np.moveaxis(model[ids,z+1],-1,0)
    p0,a0,c0=np.moveaxis(model[ids,0],-1,0)
    base=c0+p0*a0
    values=np.stack((c0+p*a0,c0+p0*a,c+p0*a0),axis=-1)
    joint=c+p*a
    np.testing.assert_allclose(joint,values.sum(axis=-1)-2.*base+(p-p0)*(a-a0),
                               atol=1.e-12,rtol=1.e-11)
    return values/base[...,None],joint/base


def steps(models,ids,z,alt):
    r,joint=factors(models['R'],ids,z)
    l=factors(models['R'],ids,alt)[0]
    e,g,u=[factors(models[k],ids,z)[0] for k in 'EGU']
    f=np.stack((r,l,e,g,u,np.broadcast_to(joint[...,None],r.shape)),axis=-1)
    if not np.all((f>0.)&np.isfinite(f)):
        raise ValueError('multiplier')
    return 1./f-1.
