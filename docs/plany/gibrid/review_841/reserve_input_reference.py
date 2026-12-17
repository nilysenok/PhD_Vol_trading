"""Independent no-IO841 process reference, built on reserve-only mathematics."""
import numpy as np
from . import reserve_geometry as R
from .reserve_input_reference_geometry import prefix,transform

def prepare(s,v,i,z,path,known,source_date,ratio,coordinates,c,cut):
    i=np.asarray(i,int)
    if z.shape!=(len(i),3) or ((i<0)|(i>=17)).any():raise ValueError('native schema')
    if len(i) and not ((s<v[:,0])&(v[:,0]<v[:,1])&(v[:,1]<v[:,2])&(v[:,2]<cut)).all():raise ValueError('joint maturity')
    eligible=np.asarray(path,bool)&np.asarray(known,bool);counts=np.bincount(i[eligible],minlength=17)
    updates=np.array([len(np.unique(source_date[eligible&(i==name)])) for name in range(17)])
    shapes=np.array([len(set(ratio[eligible&(i==name)])) for name in range(17)])
    active=np.flatnonzero((counts>=22)&(updates>=22)&(shapes>=11));selected=eligible&np.isin(i,active);take=np.flatnonzero(selected)
    out=dict(counts=counts,updates=updates,shapes=shapes,active=active,selected=selected,take=take,policy=np.array('COLD_LJ'),rank=np.zeros(2,int),potential=np.array(False))
    if len(active)<9:return out
    g=prefix(s,i,coordinates,c,take,counts);cc,q,u=transform(g,coordinates[take],c[take]);private=R.private_design(i[take],z[take],active)
    xa=np.column_stack((private,np.ones(len(take)),cc));out.update(geometry=g,XA=xa,source_u=u,Xq=q,policy=np.array('A_ONLY'))
    if not g['knots_valid']:return out
    rank=R.rank(xa,q,u,g['weights'])
    if not np.isfinite(rank['augmented_spectrum'][0]) or rank['augmented_spectrum'][0]<=0:raise ArithmeticError('augmented scale')
    out.update(rank=np.array([rank['level_rank'],rank['shape_rank']]),full_spectrum=rank['augmented_spectrum'],reference=np.array(rank['augmented_spectrum'][0]),tau=np.array(rank['tau']),nuisance_A=rank['nuisance_a'],residual_level=rank['level_residual'],nuisance_L=rank['nuisance_l'],residual_shape=rank['shape_residual'],preconditioner_cholesky=np.linalg.cholesky(g['M']))
    if rank['level_rank']==15 and rank['shape_rank']==1:out['policy']=np.array('FULL')
    return out

def query_support(spec,u,pairknown,path,legacy,z,LJ):
    active=np.zeros(17,bool);active[spec['active']]=True
    if LJ.ndim!=2 or LJ.shape[1]!=17 or z.shape!=LJ.shape+(3,):raise ValueError('query schema')
    common=pairknown[:,None]&path&np.isfinite(LJ)&(LJ>0);ready=common.copy()
    ready[:,active]&=legacy[:,active]&np.isfinite(z[:,active]).all(axis=2)
    counts=np.zeros(17,int)
    for i in np.flatnonzero(active):counts[i]=int(sum(ready[:,i]&np.isfinite(u)&(abs(u)>1e-12)))
    potential=str(spec['policy'])=='FULL' and sum(counts[active]>=22)>=9
    return dict(query_common_ready=common,query_joint_ready=ready,query_potential_counts=counts,potential=np.array(potential))
