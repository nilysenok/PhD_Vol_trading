"""Independent full issue/details verifier tested only on artificial arrays."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import queue837
from kernel import issue
from native_inputs import calendar
rng=np.random.default_rng(10837)
z=rng.uniform(-1,1,(70,3));c=rng.uniform(0,1,(70,3));q=rng.uniform(-1,1,(70,2))
zq=rng.uniform(-1,1,(5,3));cq=rng.uniform(0,1,(5,3));qq=rng.uniform(-1,1,(5,2));q0=np.array([.1,.2])
r=np.exp(rng.normal(0,.3,70));d=np.arange(70);v=d//5;parent=np.ones(5);valid=np.array([1,1,1,1,0],bool)
primary,stats,details=queue837.issue(z,zq,c,cq,q,qq,q0,r,d,v,parent,valid,detailed=True)
own,ss,mass,mu,cap,known=issue(z,c,q,zq,cq,qq,q0,r,d,v,parent,valid)
np.testing.assert_allclose(own,primary,atol=1.e-12,rtol=1.e-12)
np.testing.assert_allclose(ss,stats,atol=1.e-8,rtol=1.e-11,equal_nan=True)
for left,right in [(mass,details['mass']),(mu,details['mu'])]:np.testing.assert_allclose(left,right,atol=1.e-12,rtol=1.e-12,equal_nan=True)
np.testing.assert_array_equal(cap,details['capped']);np.testing.assert_array_equal(known,details['weights_known'])
# Distinct private calendars and no current outcomes when targets=False.
names=[f'T{j}' for j in range(17)]
rows=[dict(ticker=name,date=date,rv=float(k+1)) for name in names for k,date in enumerate(pd.bdate_range('2014-01-01',periods=60))]
frame=pd.DataFrame(rows);origin=np.array(['2014-02-20'],dtype='datetime64[D]')
_,_,dates,Y=calendar(frame,names,origin,targets=False);assert np.isnan(Y).all() and np.isnat(dates).all()
_,_,dates,Y=calendar(frame,names,origin);assert np.isfinite(Y).all() and (dates>origin[:,None,None]).all()
print('PASS independent real-verifier synthetic details/masks/ESS/native targets/query-no-Y')
