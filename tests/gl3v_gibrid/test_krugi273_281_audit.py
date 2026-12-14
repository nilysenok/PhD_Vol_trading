from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
D=Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka'
def load(name):
    s=importlib.util.spec_from_file_location(name,D/(name+'.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
a=load('krugi273_275');b=load('krugi279_281')


def test_gate_stops_before_real_sources():
    for module in (a,b):
        module.APPROVED=False
        with pytest.raises(AssertionError,match='admission'):module.require_gate()


def test_weekend_plan_forward_and_adjacent_weekdays_and_code():
    q=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-06-01']*3)})
    # Unique row keys in real source; test each PF separately.
    plans=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2020-06-01']),
          'known':pd.to_datetime(['2020-05-30']),'plan':pd.to_datetime(['2020-06-06']),'code':['XMET']})
    for day,expected in [('2020-06-05',[1,0,0]),('2020-06-08',[0,1,0]),('2020-06-09',[0,0,1]),('2020-06-06',[0,0,0])]:
        one=q.iloc[:1];PF=np.array([day],dtype='datetime64[ns]')
        np.testing.assert_array_equal(a.plan_features(one,PF,plans,273),[expected])
        np.testing.assert_array_equal(a.plan_features(one,PF,plans,275),[expected])
        np.testing.assert_array_equal(a.plan_features(one,PF,plans,274),np.zeros((1,3)))


def notices():
    rows=[('9','2020-01-01T10:00','2020-01-02','plan','2020-02-01'),
          ('10','2020-01-01T10:00','2020-01-02','cancel',''),
          ('11','2020-01-02T10:00','2020-01-03','plan','2020-02-01'),
          ('12','2020-01-03T10:00','2020-01-04','plan','2020-02-02'),
          ('13','2020-02-04T10:00','2020-02-05','cancel','')]
    p=pd.DataFrame(rows,columns=['id','time','known','status','plan']).assign(ticker='A',isin='ISIN',ref='REF',code='MEET')
    for c in ('known','plan'):p[c]=pd.to_datetime(p[c])
    return p


def test_numeric_dedup_first_repeat_and_late_cancellation():
    p=notices()
    assert b.news_events(p,279).id.tolist()==['11']
    assert b.news_events(p,280).id.tolist()==['12']
    assert b.news_events(p,281).id.tolist()==['10','13']
    q=pd.DataFrame({'ticker':['A']*6,'date':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-06','2020-01-11','2020-01-24','2020-01-25'])})
    expected=np.zeros((6,3));expected[1,0]=expected[2,1]=expected[3,2]=expected[4,2]=np.log(2)
    np.testing.assert_array_equal(b.news_features(q,p,279),expected)
    # A later cancellation has no backwards effect.
    np.testing.assert_array_equal(b.news_features(q,p,279),b.news_features(q,p.iloc[:-1],279))


def test_strict_maturity_with_future_outcome_and_feature_mutation():
    p=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06','2020-01-08']),
       'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-08','2020-01-10']),
       'rv':[4.,8.,.1,2.],'F':[2.]*4})
    x=np.array([[1.,0,0],[1.,1,0],[0.,1,1],[1.,1,1]])
    changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
    xx=x.copy();xx[2:]*=30
    for k in (5,22,63):
        B,beta=a.old.old.regression(p,x,k);other,bb=a.old.old.regression(changed,xx,k)
        np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])


def test_application_preserves_CD_and_exact_baseline_at_zero():
    p=pd.DataFrame({'C':[1.2,1.1],'M':[.9,1.3],'w':[.75,.75],'K':[2.,3.],
                    'L':[1.,2.],'D':[.2,.4]})
    zero=a.old.apply(p,np.zeros(2));value=a.old.apply(p,np.log([2.,.5]))
    risk=p.C*p.M*(p.w*p.K+(1-p.w)*p.L)
    np.testing.assert_allclose(value,p.C*p.D+risk*np.array([2.,.5]),rtol=1e-14)
    np.testing.assert_allclose(zero,risk+p.C*p.D,rtol=1e-14)


def test_coverage_strict_maturity_current_coordinate_and_all_row_contribution():
    c=load('coverage273_281')
    p=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-01-01','2020-01-03','2020-01-04','2020-01-05']),
        'tp':pd.to_datetime(['2020-01-03','2020-01-05','2020-01-06','2020-01-07']),
        'rv':[2.]*4,'H152_P22':[1.]*4,'B':[.1,.1,0.,1e-14], 'H':[1.1,1.1,1.,1.+1e-14],
        'x1':[1,1,1,0],'x2':[0,0,0,1],'x3':[0,0,0,0]})
    r=c.coverage(p,'H')
    assert (r['nonzero'],r['papers'],r['mature'],r['changed'])==(4,1,1,2)
    assert r['delta_other']!=0
    np.testing.assert_allclose(r['delta'],r['delta_changed']+r['delta_other'],rtol=1e-14)
