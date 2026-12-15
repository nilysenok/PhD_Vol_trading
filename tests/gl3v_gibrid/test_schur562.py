"""Independent K565 Schur checks against augmented least squares; synthetic only."""
import numpy as np
import pytest

RIDGE=22.
LABELS=((5,'P'),(5,'V'),(22,'P'),(22,'V'))


def donors_sample():
    rng=np.random.default_rng(562)
    result={}
    for i,name in enumerate(['A','B','C','D']):
        n=27+3*i
        indices=np.sort(rng.choice(55,size=n,replace=False))
        dates=np.datetime64('2015-01-01','ns')+indices.astype('timedelta64[D]')
        w=np.exp(rng.uniform(-2,3,n))
        W=rng.normal(size=(n,3));W-=W.mean(axis=0)
        x=.6*W[:,0]+rng.normal(size=n);x-=x.mean()
        z=np.tanh(.3*W[:,0]-.2*W[:,1]+(.2+.15*i)*x+rng.normal(size=n))
        result[name]=(dates,np.column_stack([W,x,z]),w)
    return result


def augmented(design,response,weights,penalized):
    width=design.shape[1]
    regularizer=np.zeros((penalized,width))
    regularizer[np.arange(penalized),np.arange(penalized)]=np.sqrt(RIDGE)
    A=np.vstack([np.sqrt(weights)[:,None]*design,regularizer])
    b=np.r_[np.sqrt(weights)*response,np.zeros(penalized)]
    beta=np.linalg.lstsq(A,b,rcond=None)[0]
    residual=np.sum(A*beta,axis=1)-b
    scale=max(1.,np.max(np.abs(np.sum(A*b[:,None],axis=0))))
    assert np.max(np.abs(np.sum(A*residual[:,None],axis=0)))<=1.e-10*scale
    return beta


def direct(donors,excluded,k,variant):
    remaining=[v for name,v in donors.items() if name!=excluded]
    if not remaining:return 0.
    p=remaining[0][1].shape[1]-2
    count=sum(len(a) for _,a,_ in remaining)
    weights=np.concatenate([w for _,_,w in remaining])
    response=np.concatenate([a[:,-1] for _,a,_ in remaining])
    if k==5:
        private=p*len(remaining) if variant=='P' else 0
        design=np.zeros((count,private+1));pos=0
        for j,(_,a,_) in enumerate(remaining):
            end=pos+len(a)
            if variant=='P':design[pos:end,j*p:(j+1)*p]=a[:,:p]
            design[pos:end,-1]=a[:,-2];pos=end
        return augmented(design,response,weights,private+1)[-1]
    joined=np.concatenate([a for _,a,_ in remaining])
    if variant=='V':return augmented(joined[:,:-1],response,weights,p+1)[p]
    dates=np.concatenate([d for d,_,_ in remaining])
    _,inverse=np.unique(dates,return_inverse=True)
    # Full dummy set and no intercept: date coefficients are not penalized.
    dummies=np.eye(inverse.max()+1)[inverse]
    design=np.column_stack([joined[:,:-1],dummies])
    return augmented(design,response,weights,p+1)[p]


def schur_one(a,w):
    U=a[:,:-2]*np.sqrt(w)[:,None];x=a[:,-2]*np.sqrt(w);z=a[:,-1]*np.sqrt(w)
    if U.shape[1]:
        cross=np.sum(U*x[:,None],axis=0)
        rhs=np.linalg.solve(np.einsum("ni,nj->ij",U,U)+RIDGE*np.eye(U.shape[1]),np.column_stack([cross,np.sum(U*z[:,None],axis=0)]))
        H=np.sum(x*x)-np.sum(cross*rhs[:,0]);G=np.sum(x*z)-np.sum(cross*rhs[:,1])
    else:H=np.sum(x*x);G=np.sum(x*z)
    assert H>=-1.e-9
    return max(0.,H),G


def schur_reference(donors,excluded,k,variant):
    remaining=[v for name,v in donors.items() if name!=excluded]
    if not remaining:return 0.
    if k==5:
        H=G=0.
        for _,a,w in remaining:
            if variant=='V':a=a[:,-2:]
            h,g=schur_one(a,w);H+=h;G+=g
    else:
        dates=np.concatenate([d for d,_,_ in remaining]);a=np.concatenate([a for _,a,_ in remaining])
        w=np.concatenate([w for _,_,w in remaining])
        if variant=='P':
            a=a.copy()
            for day in np.unique(dates):
                mask=dates==day
                a[mask]-=np.sum(a[mask]*w[mask,None],axis=0)/w[mask].sum()
        H,G=schur_one(a,w)
    return G/(RIDGE+H)


def actual(donors):
    from models_v2.gl3v.gibrid import schur562
    result=schur562.centers(donors)
    assert set(result)==set(donors)
    for value in result.values():assert set(value)==set(LABELS)
    return result


def assert_direct(donors):
    observed=actual(donors)
    for name in donors:
        for k,variant in LABELS:
            np.testing.assert_allclose(observed[name][k,variant],direct(donors,name,k,variant),rtol=1.e-12,atol=1.e-14)
    return observed


def test_reference_schur_matches_augmented_tasks_and_unpenalized_dates():
    d=donors_sample()
    for name in d:
        for k,variant in LABELS:
            np.testing.assert_allclose(schur_reference(d,name,k,variant),direct(d,name,k,variant),rtol=1.e-12,atol=1.e-14)
    # These are deliberately distinct conditional models, not aliases.
    assert abs(direct(d,'A',5,'P')-direct(d,'A',22,'V'))>1.e-6
    assert abs(direct(d,'A',22,'P')-direct(d,'A',22,'V'))>1.e-6


def test_centers_equal_combined_augmented_least_squares():
    assert_direct(donors_sample())


def test_self_exclusion_with_changed_dates_responses_and_weights():
    d=donors_sample();before=actual(d)['A'];changed=dict(d)
    dates,a,w=d['A'];a=a.copy();a[:,-1]=-.7;a[:,:-1]*=-3
    changed['A']=(dates+np.timedelta64(200,'D'),a,w*17)
    after=actual(changed)['A']
    for label in LABELS:np.testing.assert_allclose(before[label],after[label],rtol=1.e-12,atol=1.e-14)
    assert_direct(changed)


def test_one_name_and_singleton_dates():
    d=donors_sample()
    one=actual({'A':d['A']})
    assert all(one['A'][label]==0. for label in LABELS)
    separate={name:(dates+np.timedelta64(100*j,'D'),a,w) for j,(name,(dates,a,w)) in enumerate(d.items())}
    out=assert_direct(separate)
    for name in separate:assert abs(out[name][22,'P'])<=1.e-14
    assert any(abs(out[name][5,'P'])>1.e-6 for name in out)


def test_new_singletons_have_no_within_date_information():
    d=donors_sample();before=actual(d)['A'][22,'P'];changed=dict(d)
    dates,a,w=d['B'];extra=np.array([[.2,-.4,.7,.8,.6],[-.2,.4,-.7,-.8,-.4]])
    changed['B']=(np.r_[dates,np.array(['2016-01-04','2016-01-05'],dtype='datetime64[ns]')],np.vstack([a,extra]),np.r_[w,[.7,11.]])
    after=assert_direct(changed)['A'][22,'P']
    np.testing.assert_allclose(before,after,rtol=1.e-12,atol=1.e-14)


def test_zero_x_keeps_controls_and_zero_response():
    d=donors_sample();zero={name:(dates,np.column_stack([a[:,:-2],np.zeros(len(a)),a[:,-1]]),w) for name,(dates,a,w) in d.items()}
    out=assert_direct(zero)
    for value in out.values():assert all(value[label]==0. for label in LABELS)
    d['B']=(d['B'][0],zero['B'][1],d['B'][2])
    assert_direct(d)  # Its W rows must remain in the common P22/V22 systems.
    no_response={name:(dates,np.column_stack([a[:,:-1],np.zeros(len(a))]),w) for name,(dates,a,w) in d.items()}
    out=assert_direct(no_response)
    for value in out.values():assert all(value[label]==0. for label in LABELS)


def test_group_alignment_row_order_and_physical_weight_formula():
    d=donors_sample();before=assert_direct(d);rng=np.random.default_rng(563)
    shuffled={}
    for name,(dates,a,w) in d.items():
        order=rng.permutation(len(a));shuffled[name]=(dates[order],a[order],w[order])
    after=assert_direct(shuffled)
    for name in d:
        for label in LABELS:np.testing.assert_allclose(before[name][label],after[name][label],rtol=1.e-12,atol=1.e-14)
    real_weights={name:(dates,a,1./(1.-a[:,-1])) for name,(dates,a,_) in d.items()}
    assert_direct(real_weights)
