"""Independent table reconstruction for supplied frozen839 block arrays."""
import numpy as np
from .deep_check_math import weights,contrast,categories,borrowed,identity
from .deep_check_parameters import parameters
from .deep_check_metadata import rank_spectra,training_designs,weekly_states
RULES=('C','I','S','K')


def append(tables,name,key,**row):tables.setdefault(name,[]).append(dict(**key,**row))


def block_tables(a,y,refs,key,tables):
    ok,w=weights(y);F=refs['L_J'];eligible=a['eligible'];active=a['active']
    masks=categories(active,eligible,a['common_only'],a['fallback'])
    weekly_states(a['query_s'],a['query_source_vintage'])
    common=a['train_common'];idx=a['train_i']
    count=np.bincount(idx[common],minlength=17)
    versions=np.array([len(np.unique(a['train_source_vintage'][common&(idx==i)])) for i in range(17)])
    states=np.array([len(np.unique(a['train_q'][common&(idx==i)],axis=0)) for i in range(17)])
    np.testing.assert_array_equal(count,a['counts']);np.testing.assert_array_equal(versions,a['vintage_counts'])
    np.testing.assert_array_equal(states,a['q_counts'])
    np.testing.assert_array_equal(active,(count>=22)&(versions>=4)&(states>=3))
    np.testing.assert_array_equal(a['selected'],common&active[idx])
    D=len(np.unique(a['train_s'][a['selected']]))
    assert D==int(a['D'])
    for i in np.flatnonzero(active):
        selected=a['selected']&(idx==i)
        if len(np.flatnonzero(active))>=9:
            np.testing.assert_allclose(a['mu'][i],a['train_q'][selected].mean(0),atol=1.e-14)
            np.testing.assert_allclose(a['nu'][i],a['train_c'][selected].mean(0),atol=1.e-14)
        np.testing.assert_allclose(a['weights'][selected],D/(17*count[i]),atol=1.e-14)
    for rule in RULES:
        _,gain=contrast(y,F,refs[rule],w,ok)
        for state,row in borrowed(gain,ok,masks).items():append(tables,'borrowed_gain',key,rule=rule,state=state,**row)
    p=parameters(a,'S');delta=np.zeros((17,2)) if p is None else p['source']
    error=identity(a['query_q'],a['q0'],delta,eligible,active,a['uncapped'][2],a['uncapped'][3],a['capped'][2],a['capped'][3],F,refs['S'],refs['K'])
    for t,s in enumerate(a['query_s']):
        ready=eligible[t]&active;full=bool(ready[active].all() and active.sum()>=9)
        raw=float((a['uncapped'][2,t,ready]-a['uncapped'][3,t,ready]).sum())
        if full:assert abs(raw)<=1.e-11
        append(tables,'query_identity',key,date=str(s),ready_active=int(ready.sum()),full_active=int(full),raw_logratio_sum=raw,
            capped_logratio_sum=float(np.log(refs['S'][t,ready]/refs['K'][t,ready]).sum()),
            any_pair_cap=int((abs(a['uncapped'][2:4,t][:,ready])>.5).any()),max_raw_identity_error=error)
    for i,name in enumerate(a['names']):
        append(tables,'delta_norms',key,ticker=str(name),active=int(active[i]),delta_norm=float(np.linalg.norm(delta[i])),
            rank_pass=int(a['rank_pass']),fitted_S=int(a['fitted'][1]),rows=int(a['counts'][i]),q_states=int(a['q_counts'][i]),
            vintages=int(a['vintage_counts'][i]),query_private_ready=int(a['private_ready'][:,i].sum()))
    if int(a['m'])>=9:
        rank=rank_spectra(*training_designs(a))
        for field in ('rank','required_rank','reference','tolerance','nuisance_rank','augmented_rank'):
            np.testing.assert_allclose(rank[field],a[field],atol=2.e-11,rtol=2.e-12)
        for field in ('nuisance_singular_values','augmented_singular_values','residual_singular_values'):
            np.testing.assert_allclose(rank[field],a[field],atol=2.e-11,rtol=2.e-12)
    else:assert not a['rank_pass']
    for field in ('nuisance_singular_values','augmented_singular_values','residual_singular_values'):
        for j,value in enumerate(a[field]):append(tables,'rank_spectra',key,kind=field,index=j,sigma=float(value),reference=float(a['reference']),tolerance=float(a['tolerance']))
    append(tables,'source_coverage',key,m=int(a['m']),D=int(a['D']),rank=int(a['rank']),rank_required=int(a['required_rank']),rank_pass=int(a['rank_pass']),
        donor_vintages=len(np.unique(a['train_source_vintage'][a['selected']])),query_vintages=len(np.unique(a['query_source_vintage'])),
        common_only=int(a['common_only'].sum()),fallback=int(a['fallback'].sum()))
    return ok,w
