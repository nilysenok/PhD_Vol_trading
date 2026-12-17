"""Pure fixed DYN842 deep adapter; no IO, fitting, variants or source discovery."""
import numpy as np
from ..deep_841 import losses

CONTRASTS=(('DYNJ_D',1,0),('DYNJ_LJ',1,None),('DYND_LJ',0,None))


def require_release(proof):
    if not (proof.get('independent_train_passed') is True and proof.get('quality_released') is True):
        raise PermissionError('842_DEEP_TRAIN_AND_QUALITY_REQUIRED')


def analyze(key,native,y,target_dates,lj,proof):
    require_release(proof)
    branch,block,hs=key.split('_');h=int(hs)
    if h not in (1,5,22) or branch not in ('full','T2019') or str(native['tag'])!=branch or str(native['block'])!=block or int(native['h'])!=h:
        raise ValueError('842_DEEP_KEY_SCOPE')
    if tuple(native['rules'])!=('DYN842_D','DYN842_J'):
        raise ValueError('842_DEEP_FIXED_RULE_ORDER')
    names=np.asarray(native['names']);s=np.asarray(native['s'],dtype='datetime64[D]')
    y,v,lj=np.asarray(y),np.asarray(target_dates),np.asarray(lj)
    forecasts=np.asarray(native['forecasts'])
    if len(names)!=17 or len(set(names))!=17 or y.shape!=v.shape or y.shape!=lj.shape or forecasts.shape!=(2,*y.shape) or y.shape!=(len(s),17):
        raise ValueError('842_DEEP_DELIVERY_SHAPE')
    if np.isnat(s).any() or (s[1:]<=s[:-1]).any() or (s<native['cut']).any() or (s>native['end']).any():
        raise ValueError('842_DEEP_ORIGINAL_ISSUE_AXIS')
    ok,w=losses.m17(y);origin=np.broadcast_to(s[:,None],y.shape)
    if np.isnat(v[ok]).any() or (origin[ok]>=v[ok]).any() or (v[ok]>native['end']).any():
        raise ValueError('842_DEEP_TARGET_CLOCK')
    groups=dict(origin=origin,target_date=v,name=np.broadcast_to(names,y.shape),
        origin_month=origin.astype('datetime64[M]'),target_month=v.astype('datetime64[M]'))
    output={};transport=[]
    for label,ci,bi in CONTRASTS:
        candidate=forecasts[ci];control=lj if bi is None else forecasts[bi]
        detail=losses.cells(y,candidate,control,w,ok)
        profiles={g:losses.profiles(y,candidate,control,w,ok,a) for g,a in groups.items()}
        episodes=[dict(branch=branch,name=str(names[i]),target_date=str(v[t,i]),origin=str(s[t]),h=h,
                       gain=float(detail['gain'][t,i])) for t,i in zip(*np.where(ok))]
        output[label]=dict(cells=detail,profiles=profiles,
            concentration={g:losses.concentration(profiles[g]) for g in ('origin','target_date')},
            target_event_records=episodes,
            per_name=[dict(ticker=r['group'],n=r['n'],ordinary_delta=17*r['ordinary'],
                gain=-17*r['ordinary'],profile=17*r['profile'],scale=17*r['scale']) for r in profiles['name']])
        transport.append(dict(branch=branch,block=block,h=h,contrast=label,annual=('Q' not in block),
            ordinary_delta=float(detail['ordinary_delta'][ok].sum()),
            profile_origin=sum(r['profile'] for r in profiles['origin']),
            scale_origin=sum(r['scale'] for r in profiles['origin']),
            linear_gain=float(detail['linear_gain'][ok].sum()),convex_cost=float(detail['convex_cost'][ok].sum())))
    return dict(contrasts=output,transport=transport,original_mask=ok,original_weights=w,
        key=key,new_forecasts=0,extra_fits=0,admission_gate_changed=False)


def combine(blocks):
    records={label:[] for label,_,_ in CONTRASTS};transport=[]
    for key,block in sorted(blocks.items()):
        if block['key']!=key:raise ValueError('842_DEEP_BLOCK_IDENTITY')
        transport.extend(block['transport'])
        for label in records:records[label].extend(block['contrasts'][label]['target_event_records'])
    return dict(target_episodes={k:losses.episode_registry(v) for k,v in records.items()},
        transport=transport,cross_h_loss_pooled=False,partitions_additive=False,new_candidates=0)


def mechanism(phi,loadings,stationary,state_mean,state_covariance,*,fit_passed=False):
    """Unscored fixed-theta log-risk moments; receives no Y or forecasts."""
    if fit_passed is not True:raise PermissionError('842_MECHANISM_FIXED_FIT_REQUIRED')
    phi,lam,stat,mu,P=map(np.asarray,(phi,loadings,stationary,state_mean,state_covariance))
    if phi.shape!=(18,) or lam.shape!=(17,) or stat.shape!=(18,) or mu.ndim!=2 or mu.shape[1]!=18 or P.shape!=(len(mu),18,18):
        raise ValueError('842_MECHANISM_SHAPE')
    if not all(np.isfinite(a).all() for a in (phi,lam,stat,mu,P)) or (abs(phi)>=1).any() or (stat<=0).any():
        raise ValueError('842_MECHANISM_DOMAIN')
    np.testing.assert_allclose(P,P.transpose(0,2,1),atol=1e-11,rtol=0.)
    common_mean=mu[:,0,None]*lam[None,:];private_mean=mu[:,1:]
    common_var=P[:,0,0,None]*lam[None,:]**2
    private_var=np.diagonal(P,axis1=1,axis2=2)[:,1:]
    covariance_cross=2*P[:,0,1:]*lam[None,:]
    return dict(common_phi=float(phi[0]),private_phi=phi[1:].copy(),common_loadings=lam.copy(),
        issued_logrisk_mean=common_mean+private_mean,common_mean=common_mean,private_mean=private_mean,
        issued_logrisk_variance=common_var+private_var+covariance_cross,
        common_variance=common_var,private_variance=private_var,covariance_cross=covariance_cross,
        stationary_logrisk_mean=np.zeros(17),stationary_logrisk_variance=lam*lam*stat[0]+stat[1:],
        issued_latent_mean=mu.copy(),issued_latent_covariance=P.copy(),
        stationary_latent_variance=stat.copy(),counterfactual_scores_computed=False,
        forecasts_generated=0,parameters_changed=False)
