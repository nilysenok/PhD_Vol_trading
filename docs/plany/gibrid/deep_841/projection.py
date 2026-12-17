"""Target-free H30 onto FULL XL; the declared original XS tau is never changed."""
import numpy as np
from . import rich_basis as rich


def fit(arrays):
    policy=str(arrays['policy'])
    if policy=='COLD_LJ':return dict(status='UNAVAILABLE',reason='COLD_LJ',admission_gate=False)
    if not bool(arrays['geometry_knots_valid']):
        return dict(status='UNAVAILABLE',reason='PRIMARY_TIED_KNOTS',admission_gate=False)
    take=np.asarray(arrays['take'],int);s=arrays['train_s'][take]
    if not (arrays['train_v'][take,2]<arrays['cut']).all():
        raise ValueError('841_DEEP_RICH_IMMATURE_SELECTED_ROWS')
    coordinate=np.asarray(arrays['train_source_coordinates'])[take]
    calendar=np.asarray(arrays['train_source_c'])[take]
    origins=np.asarray(arrays['geometry_origins'])
    positions=[]
    for day in origins:
        at=np.flatnonzero(s==day)
        if not len(at):raise ValueError('841_DEEP_RICH_PAST_ORIGIN_MISSING')
        np.testing.assert_array_equal(coordinate[at],np.broadcast_to(coordinate[at[0]],(len(at),2)))
        np.testing.assert_array_equal(calendar[at],np.broadcast_to(calendar[at[0]],(len(at),4)))
        positions.append(at[0])
    if not np.array_equal(np.unique(s),origins) or not (s<arrays['cut']).all():
        raise ValueError('841_DEEP_RICH_EXACT_PAST_DOMAIN')
    ell_mean=float(arrays['geometry_means'][0]);c_mean=arrays['geometry_c_mean']
    macro_x=coordinate[positions,0]-ell_mean
    num,den=arrays['geometry_origin_weight_num'],arrays['geometry_origin_weight_den']
    k=rich.knots(macro_x,num,den)
    np.testing.assert_array_equal(k[[0,2,4,6]],arrays['geometry_knots'])
    if not (np.diff(k)>0).all():
        return dict(status='UNAVAILABLE',reason='RICHER_TIED_KNOTS',knots=k,admission_gate=False)
    mean=rich.center(macro_x,k,num,den)
    target=rich.centered_block(coordinate[:,0]-ell_mean,calendar-c_mean,k,mean)
    xa,xq=np.asarray(arrays['XA']),np.asarray(arrays['Xq'])
    if xq.shape!=(len(take),15) or xa.shape[0]!=len(take):
        raise ValueError('841_DEEP_FULL_XL_DOMAIN')
    xl=np.column_stack((xa,xq));w=np.asarray(arrays['geometry_weights'],float)
    tau=float(arrays['tau'])
    if not np.isfinite(tau) or tau<=0 or w.shape!=(len(take),) or (w<=0).any():
        raise ValueError('841_DEEP_ORIGINAL_XS_TAU_WEIGHT')
    weighted=xl*np.sqrt(w)[:,None];h=target*np.sqrt(w)[:,None]
    u,singular,vt=np.linalg.svd(weighted,full_matrices=False);kept=singular>tau
    coeff=np.einsum('ki,kj->ij',vt[kept],
        np.einsum('ki,kj->ij',u[:,kept],h,optimize=False)/singular[kept,None],optimize=False)
    residual=h-np.einsum('ni,ij->nj',weighted,coeff,optimize=False)
    spectrum=np.linalg.svd(residual,compute_uv=False)
    if not np.isfinite(coeff).all() or not np.isfinite(spectrum).all():
        raise ArithmeticError('841_DEEP_RICH_PROJECTION_NONFINITE')
    return dict(status='AVAILABLE',policy=policy,issued_L_is_fitted=(policy=='FULL'),
        knots=k,basis_mean=mean,ell_mean=ell_mean,c_mean=np.asarray(c_mean).copy(),
        coefficient=coeff,tau=tau,tau_source='INPUT_ORIGINAL_AUGMENTED_XS',
        nuisance_spectrum=singular,retained_nuisance_rank=int(kept.sum()),
        original_XS_spectrum=np.asarray(arrays['full_spectrum']).copy(),
        residual_spectrum=spectrum,residual_rank=int((spectrum>tau).sum()),
        nominal_H_columns=30,theoretical_added_dimension_at_most=15,
        training_residual=residual/np.sqrt(w)[:,None],admission_gate=False)


def query(projection,arrays):
    shape=arrays['query_LJ'].shape
    result=np.full(shape+(30,),np.nan);defined=np.zeros(shape,bool)
    if projection['status']!='AVAILABLE':return result,defined
    active=np.asarray(arrays['active'],int);is_active=np.zeros(17,bool);is_active[active]=True
    ready=np.asarray(arrays['query_common_ready'],bool).copy()
    ready[:,active]&=np.asarray(arrays['query_joint_ready'],bool)[:,active]
    for t,i in zip(*np.where(ready)):
        coordinates=arrays['query_source_coordinates'][t];c=arrays['query_C'][t]
        q=arrays['query_level'][t]
        if not (np.isfinite(coordinates).all() and np.isfinite(c).all() and np.isfinite(q).all()):continue
        private=np.zeros(3*len(active))
        if is_active[i]:
            z=arrays['query_z'][t,i]
            if not np.isfinite(z).all():continue
            local=int(np.flatnonzero(active==i).item());private[3*local:3*local+3]=z
        xl=np.r_[private,1.,c,q]
        h=rich.centered_block(np.array([coordinates[0]-projection['ell_mean']]),c[None],
                             projection['knots'],projection['basis_mean'])[0]
        result[t,i]=h-np.einsum('i,ij->j',xl,projection['coefficient'],optimize=False)
        defined[t,i]=True
    return result,defined
