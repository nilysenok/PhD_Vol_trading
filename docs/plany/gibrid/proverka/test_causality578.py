"""Additional direct checks of pre-registered K581 causality, synthetic only."""
import numpy as np
import pandas as pd
import krug578 as m

def test_two_negative_covariances():
 valid=np.zeros(50,bool);valid[[0,1,2,3,25,26,27,28]]=1
 C=np.ones(50,int);B=np.zeros(50,int);A=np.zeros(50,int)
 B[[1,3,26,28]]=1;A[[0,2,25,27,28]]=1
 x,_,_=m.phase(C,B,A,np.ones(50,bool),valid)
 assert x[0]==0 and x[1]==1  # -1/4 -> -1/8, not a high positive association

def test_external_price_future_mutation_and_physical_crop():
 rng=np.random.default_rng(591)
 arrays=[np.exp(rng.normal(0,.01,(5,51)).cumsum(1)) for _ in range(3)]
 full=m.market_features(arrays)
 np.testing.assert_array_equal(full[:3],m.market_features([a[:3].copy() for a in arrays]))
 changed=[a.copy() for a in arrays]
 for a in changed:a[3:]=np.exp(rng.normal(0,1,(2,51)))
 np.testing.assert_array_equal(full[:3],m.market_features(changed)[:3])

def test_own_personal_lag_after_market_feature_construction():
 rng=np.random.default_rng(592);days=pd.date_range('2015-03-01',periods=5)
 arrays=[np.exp(rng.normal(0,.01,(5,51)).cumsum(1)) for _ in range(3)]
 values=m.market_features(arrays);values[1,:]=np.nan
 tab=pd.DataFrame(values,index=days,columns=m.FIELDS)
 query=pd.DataFrame(dict(ticker=['a','a'],date=[days[2],days[4]],B=1.))
 full=m.append({'a':tab},query);assert full.loc[0,list(m.FIELDS)].isna().all()
 assert full.feature_source.iloc[0]==days[1]
 cropped=m.append({'a':tab.loc[tab.index<days[4]]},query)
 pd.testing.assert_frame_equal(full,cropped)
 changed=tab.copy();changed.loc[days[4]:]=999.
 pd.testing.assert_frame_equal(full,m.append({'a':changed},query))
