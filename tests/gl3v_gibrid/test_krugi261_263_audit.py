from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('audit261',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi261_263.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def event():
    return pd.DataFrame({'ticker':['A'],'known':pd.to_datetime(['2024-06-01']),
       'stop':pd.to_datetime(['2200-01-01']),'record':pd.to_datetime(['2024-06-07']),'amount':[10.]})


def test_h1_zero_shift_is_only_current_risk_not_future_price():
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2024-06-07'])})
    prices=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2024-06-06','2024-06-07','2024-06-10']),'close':[100.,1.,1.]})
    minus=a.mix(a.calendar.bank(rows,0,event(),prices));current=a.mix(a.calendar.bank(rows,1,event(),prices));plus=a.mix(a.calendar.bank(rows,2,event(),prices))
    np.testing.assert_allclose(minus,[.0075]);np.testing.assert_array_equal(current,[0.]);np.testing.assert_array_equal(plus,[0.])
    changed=prices.copy();changed.loc[changed.date.ge('2024-06-07'),'close']=1e6
    np.testing.assert_array_equal(minus,a.mix(a.calendar.bank(rows,0,event(),changed)))


def test_diagonal_calendar_mixture_and_early_versions():
    np.testing.assert_allclose(a.mix(np.array([[1.,2.,3.,4.]])),[.75*(1+2+2.5)/3])
    rows=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2024-06-07'])})
    prices=pd.DataFrame({'ticker':['A'],'date':pd.to_datetime(['2024-06-06']),'close':[100.]})
    late=event();late['known']=pd.Timestamp('2024-06-08')
    np.testing.assert_array_equal(a.mix(a.calendar.bank(rows,0,late,prices)),[0.])


def sample():
    return pd.DataFrame({'ticker':['A','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
        'tp':pd.to_datetime(['2020-01-03','2020-01-06','2020-01-08']),
        'D':[1.,1.,1.],'C':[1.,1.,1.],'F':[2.,2.,2.],'rv':[4.,8.,.1]})


def test_exact_transfer_and_unchanged_target_or_empty_history():
    p=sample();T=np.full(3,2.)
    W,D,f=a.transfer(p,T,5)
    #a=.5,e=2 before one mature row: g=.5,H=.25
    market=.5/17.25;expected=(.5+5*market)/5.25
    np.testing.assert_allclose(W[:2],[0.,expected]);np.testing.assert_allclose(D[1],1+expected)
    np.testing.assert_allclose(f[1],2+expected)
    W,D,f=a.transfer(p,p.D.to_numpy(),5);np.testing.assert_array_equal(D,p.D);np.testing.assert_array_equal(f,p.F)


def test_future_targets_and_shift_inputs_do_not_change_today():
    p=sample();T=np.full(3,2.)
    changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
    other=T.copy();other[2]=1000
    for k in (5,22,63):
        left=a.transfer(p,T,k);right=a.transfer(changed,other,k)
        for j in range(3):np.testing.assert_array_equal(left[j][1:2],right[j][1:2])
