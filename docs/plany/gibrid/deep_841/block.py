"""Pure fixed841 diagnostic adapter; receives released arrays, never reads files."""
from hashlib import sha256
import numpy as np
from . import projection,attribution,losses,moments

CONTRASTS=(('SL',2,1),('SK',2,3),('LA',1,0),('ALJ',0,None),
           ('LLJ',1,None),('SLJ',2,None),('KLJ',3,None))


def source_groups(arrays):
    known=np.asarray(arrays['query_source_known'],bool)
    dates=arrays['query_source_date'];versions=arrays['query_source_snapshot_versions']
    group=np.full(len(known),'UNKNOWN_SOURCE',dtype='U80');identities={}
    for t in np.flatnonzero(known):
        if np.isnat(dates[t]):raise ValueError('841_DEEP_KNOWN_SOURCE_WITHOUT_DATE')
        digest=sha256(str(versions[t]).encode()).hexdigest()
        key=str(dates[t])+'|'+digest;group[t]=key
        identities[key]=dict(observation_date=str(dates[t]),snapshot_versions=str(versions[t]))
    return group,dict(identities=identities,unique_observation_dates=len(np.unique(dates[known])),
        unique_exact_ratios=len(set(np.asarray(arrays['query_source_ratio'])[known].tolist())),
        known_origins=int(known.sum()),unknown_origins=int((~known).sum()),
        statistical_independence_claimed=False)


def analyze(arrays,head,y,target_dates):
    for key in ('tag','block','h','cut','end','names','s','query_LJ','active'):
        np.testing.assert_array_equal(arrays[key],head[key])
    if str(arrays['policy'])!=str(head['head_policy']):raise ValueError('841_DEEP_POLICY_CHANGED')
    outside=~np.asarray(head['query_ready'],bool)
    for candidate in head['forecasts']:
        np.testing.assert_array_equal(candidate[outside],arrays['query_LJ'][outside])
    y,v=np.asarray(y),np.asarray(target_dates)
    if y.shape!=arrays['query_LJ'].shape or v.shape!=y.shape:
        raise ValueError('841_DEEP_EXACT_RELEASED_TARGET_DOMAIN')
    ok,w=losses.m17(y);s=np.broadcast_to(arrays['s'][:,None],y.shape)
    if np.isnat(v[ok]).any() or (s[ok]>=v[ok]).any() or (v[ok]>arrays['end']).any():
        raise ValueError('841_DEEP_ORIGINAL_TARGET_CLOCK_PURGE')
    source_group,source=source_groups(arrays)
    groupings=dict(origin=s,target_date=v,origin_month=s.astype('datetime64[M]'),
        target_month=v.astype('datetime64[M]'),name=np.broadcast_to(arrays['names'],y.shape),
        source_update=np.broadcast_to(source_group[:,None],y.shape))
    components=attribution.components(arrays,head);contrasts={}
    for label,ci,bi in CONTRASTS:
        candidate=head['forecasts'][ci];control=arrays['query_LJ'] if bi is None else head['forecasts'][bi]
        detail=losses.cells(y,candidate,control,w,ok)
        profiles={g:losses.profiles(y,candidate,control,w,ok,values) for g,values in groupings.items()}
        false_up=ok&(detail['logratio']>0)&(detail['rho']<=1)
        record=dict(cells=detail,profiles=profiles,
            concentration={g:losses.concentration(rows) for g,rows in profiles.items() if g in ('origin','target_date')},
            upward_correction_when_Y_le_control=dict(count=int(false_up.sum()),
                original_weight=float(w[false_up].sum()),ordinary_harm=float(detail['ordinary_delta'][false_up].sum()),
                upward_original_weight=float(w[ok&(detail['logratio']>0)].sum()),
                interpretation='Literal subset; not all costly upward overshoots or a conditional probability'))
        if label in ('SL','LA') and components['fitted_LS']:
            keys=('private','common','calendar','level','shape','cap_residual')
            gains={key:w*(detail['rho']-1)*components[label][key] for key in keys}
            for value in gains.values():value[~ok]=0.
            np.testing.assert_allclose(sum(gains.values()).sum(),detail['linear_gain'].sum(),atol=1e-11,rtol=0.)
            record['linear_component_gain']=gains
        record['target_event_records']=[dict(branch=str(arrays['tag']),name=str(arrays['names'][i]),
            target_date=str(v[t,i]),origin=str(s[t,i]),h=int(arrays['h']),gain=float(detail['gain'][t,i]))
            for t,i in zip(*np.where(ok))]
        record['source_update_records']=[dict(branch=str(arrays['tag']),source_id=source_group[t],
            origin=str(arrays['s'][t]),h=int(arrays['h']),names=int(ok[t].sum()))
            for t in range(len(y)) if source_group[t]!='UNKNOWN_SOURCE']
        contrasts[label]=record
    rich=projection.fit(arrays);residual,defined=projection.query(rich,arrays)
    moment=moments.heldout(residual,defined,y,head['forecasts'][1],w,ok,rich['status'])
    moment.update(policy=str(head['head_policy']),issued_L_is_fitted=(str(head['head_policy'])=='FULL'))
    return dict(contrasts=contrasts,components=components,source=source,rich_projection=rich,
        rich_heldout=moment,original_mask=ok,original_weights=w,feature_defined=defined,
        extra_fits=0,new_forecasts=0,admission_gate_changed=False,actual_source_reader=False)
