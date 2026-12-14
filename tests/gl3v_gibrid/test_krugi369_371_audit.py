from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit369',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi369_371.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def records():
 p=pd.DataFrame({'id':['1','2','3','4','5'],'known':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-05','2020-01-06','2020-01-01']),
 'plan':pd.to_datetime(['2020-01-10','2020-01-10','2020-01-12',None,'2020-01-04']),
 'status':['plan','plan','plan','cancel','plan'],'ref':['A','A','A','A','B']})
 p['time']=[(d-pd.Timedelta(hours=12)).isoformat() for d in p.known]
 return p.assign(ticker='X',isin='ISIN',code='MEET')


def test_exact_exposure_boundary_competing_causes_and_classes():
 c=a.chains(records());t=pd.Timestamp('2020-01-06')
 rates,none,_=a.curve(c,t,369)
 np.testing.assert_allclose(rates[1:4],[[0,0,.25],[1/3,1/3,0],[0,0,0]])
 np.testing.assert_allclose(none[1:4],[.75,1/3,1.])
 first,_,_=a.curve(c,t,370);repeat,_,_=a.curve(c,t,371)
 np.testing.assert_allclose(first[2],[.5,0,0]);np.testing.assert_allclose(repeat[2],[0,1,0])
 #Replacement exactly on plan day remains in exposure and numerator.
 p=records();extra=p.iloc[-1:].copy();extra['id']='6';extra['known']=pd.Timestamp('2020-01-04');extra['time']='2020-01-03T15:00:00';extra['status']='fact'
 r,_,_=a.curve(a.chains(pd.concat([p,extra],ignore_index=True)),t,369)
 np.testing.assert_array_equal(r[3],[0,0,1])


def test_all_future_publication_fields_are_cut_before_curve():
 p=records();t=pd.Timestamp('2020-01-04');before=a.curve(a.chains(p),t,369)
 changed=p.copy();future=changed.known.gt(t);changed.loc[future,'plan']=pd.Timestamp('2030-01-01');changed.loc[future,'status']='unknown'
 changed.loc[future,'id']=['90','91']
 after=a.curve(a.chains(changed),t,369)
 np.testing.assert_array_equal(before[0],after[0]);np.testing.assert_array_equal(before[1],after[1])
 #A next publication in the future must not become an observed replacement.
 small=a.curve(a.chains(p),pd.Timestamp('2020-01-02'),369)[0]
 np.testing.assert_array_equal(small,np.zeros_like(small))


def test_survival_product_D_boundaries_and_active_class():
 p=records().iloc[:1].copy();p['known']=pd.Timestamp('2020-01-04');p['time']='2020-01-03T12:00:00';p['plan']=pd.Timestamp('2020-01-10')
 r=list(a.chains(p).values())[0][0];current={('ISIN','A'):(r,True)}
 active=p[['id','isin','ref','known','plan']].copy()
 rates=np.zeros((5,3));rates[4]=[.2,.3,0];none=np.ones(5);none[3]=.5
 t=pd.Timestamp('2020-01-06')
 np.testing.assert_allclose(a.signal_context(current,rates,none,active,t,pd.Timestamp('2020-01-08'),369),[.1,.15,0])
 np.testing.assert_array_equal(a.signal_context(current,rates,none,active,t,t,369),np.zeros(3))
 np.testing.assert_array_equal(a.signal_context(current,rates,none,active,t,pd.Timestamp('2020-01-11'),369),np.zeros(3))
 np.testing.assert_array_equal(a.signal_context(current,rates,none,active,t,pd.Timestamp('2020-01-08'),371),np.zeros(3))


def test_first_is_first_record_not_first_valid_plan_and_day_dedup():
 p=records().iloc[:2].copy();p.loc[p.index[0],'status']='cancel'
 c=a.chains(p);t=pd.Timestamp('2020-01-05')
 assert not a.curve(c,t,370)[0].any()
 assert len(a.curve(c,t,371)[0])==3
 duplicate=p.iloc[-1:].copy();duplicate['id']='10';p.loc[p.index[-1],'id']='9'
 duplicate['plan']=pd.Timestamp('2020-01-09')
 chain=list(a.chains(pd.concat([p,duplicate],ignore_index=True)).values())[0]
 assert chain[-1].id=='10' and len(chain)==2
 #A stated past plan is still a dated replacement, though not a valid new start.
 past=duplicate.iloc[0].copy();past['known']=pd.Timestamp('2020-01-20')
 assert a.outcome(chain[-2],past)==1


def test_no_real_source_before_admission_and_slope_strict_future_targets():
 a.APPROVED=False
 with pytest.raises(AssertionError,match='admission'):a.inputs_meetings()
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[3.,4.,5.],'F':[1.]*3})
 x=np.array([[1.,0.,0.],[1.,1.,0.],[0.,1.,1.]])
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 xx=x.copy();xx[2:]*=30
 for k in (5,22,63):
  B,beta=a.slopes.regression(p,x,k);other,bb=a.slopes.regression(changed,xx,k)
  assert B[1]!=0;np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])
