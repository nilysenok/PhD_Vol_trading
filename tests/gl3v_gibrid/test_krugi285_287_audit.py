from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('audit285',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi285_287.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def sample():
    p=pd.DataFrame({'ticker':['A','B','A','B'],'date':pd.to_datetime(['2020-01-01','2020-01-01','2020-01-04','2020-01-04']),
          'tp':pd.to_datetime(['2020-01-03','2020-01-03','2020-01-06','2020-01-06']),'rv':[4.,8.,1.,3.],'F':[2.]*4})
    return p,np.array([[1.,0,0],[1.,1,0],[1.,1,1],[0.,1,1]])


def test_h1_equals165_and_decay_precedes_clip():
    p,x=sample()
    for k in (5,22,63):
        B,beta=a.transfer(p,x,p,x,1,k);old,bb=a.old.old.regression(p,x,k)
        np.testing.assert_array_equal(B,old);np.testing.assert_array_equal(beta,bb)
    q=p.iloc[2:].copy();Q=np.ones((2,3))*100
    B,b=a.transfer(p,x,q,Q,22,5)
    np.testing.assert_allclose(B,np.clip(np.einsum('ij,ij->i',Q,b)/np.sqrt(22),-np.log(2),np.log(2)))


def test_query_does_not_require_current_h1_and_maturity_strict():
    p,x=sample();q=p.iloc[:1].copy();q['date']=pd.Timestamp('2020-01-03')
    B,b=a.transfer(p,x,q,np.ones((1,3)),5,22);np.testing.assert_array_equal(b,np.zeros((1,3)))
    q['date']=pd.Timestamp('2020-01-05') # no h1 forecast on this date
    B,b=a.transfer(p,x,q,np.ones((1,3)),5,22);assert np.any(b!=0)
    changed=p.copy();changed.loc[changed.tp.ge('2020-01-05'),'rv']*=1e6
    xx=x.copy();xx[2:]*=30
    BB,bb=a.transfer(changed,xx,q,np.ones((1,3)),5,22)
    np.testing.assert_array_equal(B,BB);np.testing.assert_array_equal(b,bb)
