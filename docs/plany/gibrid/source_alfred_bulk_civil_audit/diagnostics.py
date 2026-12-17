"""Source domains/coverage only; preserves unknown, zero and negative states."""
from collections import Counter

def summarize(states):
    by_series={}
    for series in ('VIXCLS','VXVCLS'):
        group=[s for (name,_),s in states.items() if name==series]
        known=[s for s in group if s['known']]
        by_series[series]=dict(total=len(group),unknown=sum(not s['known'] for s in group),
            positive=sum(s['value']>0 for s in known),zero=sum(s['value']==0 for s in known),
            negative=sum(s['value']<0 for s in known),
            unique_observation_dates=len({s['observation_date'] for s in known}),
            unique_finite_states=len({(s['observation_date'],s['value']) for s in known}),
            age_at_origin_days=dict(sorted(Counter(s['age_at_origin_days'] for s in known).items())),
            age_at_vintage_days=dict(sorted(Counter(s['age_at_vintage_days'] for s in known).items())))
    domain=Counter()
    for v in sorted({v for _,v in states}):
        a=states[('VIXCLS',v)];b=states[('VXVCLS',v)]
        if not a['known'] and not b['known']:label='BOTH_UNKNOWN'
        elif not a['known']:label='VIX_UNKNOWN'
        elif not b['known']:label='VXV_UNKNOWN'
        elif a['observation_date']!=b['observation_date']:label='NOT_ALIGNED'
        elif a['value']<=0 or b['value']<=0:label='ALIGNED_NONPOSITIVE'
        else:label='ALIGNED_POSITIVE'
        domain[label]+=1
    return dict(by_series=by_series,paired_domain=dict(domain),no_clip=True,no_hidden_drop=True,
        no_log_or_ratio_computed=True,source_model_admission=False,predictor_admission=False)
