"""Invented arrays only; no readers or models."""
import numpy as np
from . import adapter as a


def check():
    names=np.array([f'N{i}' for i in range(17)]);s=np.array(['2016-01-04','2016-01-05'],dtype='datetime64[D]')
    y=np.ones((2,17));lj=np.ones_like(y);y[0,0]=0.;y[1,1]=np.nan
    v=np.full(y.shape,np.datetime64('2016-01-08'))
    n=dict(names=names,s=s,rules=np.array(['DYN842_D','DYN842_J']),tag=np.array('full'),block=np.array('2016'),h=np.array(22),
           cut=np.datetime64('2016-01-01'),end=np.datetime64('2016-12-31'),forecasts=np.stack([lj*1.1,lj*1.2]))
    try:a.analyze('full_2016_22',n,y,v,lj,{})
    except PermissionError:pass
    else:raise AssertionError('missing release accepted')
    out=a.analyze('full_2016_22',n,y,v,lj,dict(independent_train_passed=True,quality_released=True))
    for record in out['contrasts'].values():
        d=record['cells'];np.testing.assert_allclose(d['ordinary_delta'],d['convex_cost']-d['linear_gain'])
        assert len(record['per_name'])==17
        for groups in record['profiles'].values():
            assert abs(sum(r['profile']+r['scale'] for r in groups)-d['ordinary_delta'].sum())<1e-11
    bundle=a.combine({'full_2016_22':out});assert len(bundle['transport'])==3
    assert bundle['cross_h_loss_pooled'] is False
    P=np.broadcast_to(np.eye(18),(2,18,18)).copy();P[:,0,1]=P[:,1,0]=.1
    diag=a.mechanism(np.full(18,.5),np.arange(17)/17,np.ones(18),np.ones((2,18)),P,fit_passed=True)
    H=np.column_stack([np.arange(17)/17,np.eye(17)])
    direct=np.einsum('ia,tab,ib->ti',H,P,H,optimize=False)
    np.testing.assert_allclose(diag['issued_logrisk_variance'],direct)
    assert diag['counterfactual_scores_computed'] is False and diag['forecasts_generated']==0
    print('PASS fake842 deep: 3 fixed contrasts, M17 original mask, profile/scale, episodes, unscored fixed-theta moments')


if __name__=='__main__':check()
