from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit348',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi348_350.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def sample():
    return pd.DataFrame({'ticker':['A','B','A','C'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-05','2020-01-04']),
       'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-07','2020-01-06']),'rv':[1.,2.,.5,2.],a.BASE:[1.]*4})


def test_global_unit_prior_personal_prior_is_current_global_not_63():
    p=sample();u=np.array([.5,.4,.3,.2]);v=a.trust(p,u)
    np.testing.assert_array_equal(v['P5'],1.)
    #Only A:first is mature by origin Jan4; y=0,Q=.25.
    np.testing.assert_allclose(v['P22'],[1.,.8,.8,.8])
    np.testing.assert_allclose(v['P63'],[1.,.8,.8/1.25,.8])


def test_exact_tp_boundary_and_future_mutation_of_targets_and_directions():
    p=sample();p.loc[1,'date']=pd.Timestamp('2020-01-03');u=np.array([.5,.4,.3,.2])
    assert a.trust(p,u)['P22'][1]==1.
    changed=p.copy();cut=pd.Timestamp('2020-01-04');changed.loc[changed.tp.ge(cut),'rv']=1e10
    modified=u.copy();modified[changed.tp.ge(cut)]=-np.log(2)
    mask=p.date.le(cut)
    for key,value in a.trust(p,u).items():np.testing.assert_array_equal(value[mask],a.trust(changed,modified)[key][mask])


def test_intensity_bounds_and_zero_u_neutral_trust():
    p=sample();u=np.full(len(p),.5)
    p['rv']=1e9
    assert a.trust(p,u)['P22'][1]==1.
    p['rv']=.001
    #One negative mature target:1+.5*(-.875)=.5625 over1.25.
    np.testing.assert_allclose(a.trust(p,u)['P22'][1],.5625/1.25)
    for value in a.trust(p,np.zeros(len(p))).values():np.testing.assert_array_equal(value,1.)
    q=pd.concat([p.iloc[:1]]*10,ignore_index=True);q['ticker']='A';q['date']=pd.date_range('2000-01-01',periods=10);q['tp']=q.date+pd.Timedelta(days=1)
    for value in a.trust(q,np.full(10,.5)).values():assert ((value>=0)&(value<=1)).all()
    assert a.trust(q,np.full(10,.5))['P22'][-1]==0.


def test_clip_u_before_intensity_and_coefficients_not_new_regression():
    x=np.array([[4.,0.,0.],[-4.,0.,0.],[0.,0.,0.]]);beta=np.array([1.,2.,3.]);intensity=np.array([.25,.25,1.])
    u,b,B=a.transfer(x,beta,intensity)
    np.testing.assert_allclose(u,[np.log(2),-np.log(2),0.]);np.testing.assert_allclose(B,[.25*np.log(2),-.25*np.log(2),0.])
    np.testing.assert_array_equal(b,intensity[:,None]*beta)
    assert np.mean(abs(x[:,0]*b[:,0]))>np.mean(abs(B))


def test_disabled_standardized_features_keep_zero_with_nonzero_beta():
    raw=np.array([[0.,0.,0.],[.2,-.3,.4]])
    x=a.old.early.standardize(raw,np.array([1.,2.,3.]),np.ones(3),False)
    np.testing.assert_array_equal(x,0.)
    u,b,B=a.transfer(x,np.array([1.,2.,3.]),np.ones(2));np.testing.assert_array_equal(u,0.);np.testing.assert_array_equal(B,0.)
    assert np.any(b!=0)


def test_channels_use_absolute_x_and_raw_product_before_u_clip(monkeypatch):
    frame=pd.DataFrame({'x1':[-4.,4.],'x2':[0.,0.],'x3':[0.,0.],'b1':[.25,.25],'b2':[.5,.5],'b3':[.75,.75]})
    monkeypatch.setattr(a,'forecasts',lambda *args:{'P22':frame})
    expected=pd.DataFrame([dict(h=h,channel=f'x{j}',mean_x=4. if j==1 else 0.,mean_abs=1. if j==1 else 0.) for h in (1,5,22) for j in (1,2,3)])
    monkeypatch.setattr(a.pd,'read_csv',lambda *args,**kwargs:expected);a.channels(348)
