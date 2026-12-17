"""Independent H30 past quantiles, full-XL projection and heldout coverage."""
from fractions import Fraction
from math import fsum
import numpy as np
from . import REVIEW_DEEP_REFERENCE as reference


def basis(x,k):
    x=np.asarray(x);clipped=np.clip(x,k[0],k[-1]);out=reference.basis(clipped,k)
    for endpoint,mask in ((k[0],x<k[0]),(k[-1],x>k[-1])):
        if not mask.any():continue
        derivative=lambda j:3*(max(endpoint-k[j],0.)**2-max(endpoint-k[-1],0.)**2)/(k[-1]-k[j])
        slope=np.r_[1.,[(derivative(j)-derivative(len(k)-2))/(k[-1]-k[0])**2 for j in range(len(k)-2)]]
        out[mask]=reference.basis(np.array([endpoint]),k)[0]+(x[mask]-endpoint)[:,None]*slope
    return out


def rich(a,y,f,w,ok):
    shape=y.shape;defined=np.zeros(shape,bool);qres=np.full(shape+(30,),np.nan);policy=str(a['policy'])
    if policy=='COLD_LJ':p=dict(status='UNAVAILABLE',reason='COLD_LJ',admission_gate=False)
    elif not bool(a['geometry_knots_valid']):p=dict(status='UNAVAILABLE',reason='PRIMARY_TIED_KNOTS',admission_gate=False)
    else:
        take=a['take'];s=a['train_s'][take];coords=a['train_source_coordinates'][take];calendar=a['train_source_c'][take]
        positions=np.array([np.flatnonzero(s==day)[0] for day in a['geometry_origins']]);x=coords[positions,0]-a['geometry_means'][0]
        weights=[Fraction(str(n))/Fraction(str(d)) for n,d in zip(a['geometry_origin_weight_num'],a['geometry_origin_weight_den'])]
        # Preserve the selected K5 grid even when duplicate knots prevent its use.
        try:k=reference.knots(x,weights,5)
        except ValueError:
            pairs=sorted(zip(x,weights),key=lambda r:r[0]);total=sum(weights,Fraction());middle=[]
            for j in range(1,6):
                mass=Fraction()
                for value,m in pairs:
                    mass+=m
                    if mass>=total*Fraction(j,6):middle.append(value);break
            k=np.r_[min(x),middle,max(x)]
        np.testing.assert_array_equal(k[[0,2,4,6]],a['geometry_knots'])
        if not (np.diff(k)>0).all():p=dict(status='UNAVAILABLE',reason='RICHER_TIED_KNOTS',knots=k,admission_gate=False)
        else:
            probability=np.array([float(m/sum(weights,Fraction())) for m in weights]);B=basis(x,k)
            mean=np.array([fsum(probability*B[:,j]) for j in range(6)])
            H=reference.level(calendar-a['geometry_c_mean'],basis(coords[:,0]-a['geometry_means'][0],k)-mean)
            xl=np.column_stack((a['XA'],a['Xq']));ww=a['geometry_weights'];tau=float(a['tau'])
            coefficient,residual=reference.project(xl,H,ww,tau)
            singular=np.linalg.svd(xl*np.sqrt(ww)[:,None],compute_uv=False)
            spectrum=np.linalg.svd(residual*np.sqrt(ww)[:,None],compute_uv=False)
            p=dict(status='AVAILABLE',policy=policy,issued_L_is_fitted=policy=='FULL',knots=k,basis_mean=mean,ell_mean=float(a['geometry_means'][0]),c_mean=a['geometry_c_mean'].copy(),coefficient=coefficient,tau=tau,tau_source='INPUT_ORIGINAL_AUGMENTED_XS',nuisance_spectrum=singular,retained_nuisance_rank=int((singular>tau).sum()),original_XS_spectrum=a['full_spectrum'].copy(),residual_spectrum=spectrum,residual_rank=int((spectrum>tau).sum()),nominal_H_columns=30,theoretical_added_dimension_at_most=15,admission_gate=False)
            active=set(a['active'].tolist());lookup={int(i):j for j,i in enumerate(a['active'])};ready=a['query_common_ready'].copy();ready[:,a['active']]&=a['query_joint_ready'][:,a['active']]
            for t,i in zip(*np.where(ready)):
                coordinate=a['query_source_coordinates'][t];c=a['query_C'][t];q=a['query_level'][t]
                if not(np.isfinite(coordinate).all() and np.isfinite(c).all() and np.isfinite(q).all()):continue
                private=np.zeros(3*len(active))
                if i in active:
                    z=a['query_z'][t,i]
                    if not np.isfinite(z).all():continue
                    j=lookup[i];private[3*j:3*j+3]=z
                row=np.r_[private,1.,c,q];h=reference.level(c[None],basis(np.array([coordinate[0]-p['ell_mean']]),k)-mean)[0]
                qres[t,i]=h-np.einsum('i,ij->j',row,coefficient,optimize=False);defined[t,i]=True
    at=defined&ok;mass=float(w[ok].sum());coverage=float(w[at].sum())
    moment=dict(projection_status=p['status'],coverage_weight=coverage,unavailable_weight=mass-coverage,original_M17_weight=mass,defined_counts_by_name=at.sum(0),positive_counts_by_name=ok.sum(0),renormalized=False,loss_mask_changed=False,admission_gate=False)
    if at.any():moment.update(status='AVAILABLE',moment=np.array([fsum(w[at]*qres[at,j]*(1-y[at]/f[at])) for j in range(30)]),coordinate_comparability='CUT_SPECIFIC_BASIS')
    else:moment.update(status='UNAVAILABLE_NO_DEFINED_HELDOUT_ROWS',moment=None)
    moment.update(policy=policy,issued_L_is_fitted=policy=='FULL')
    return p,moment,defined
