import sys
sys.dont_write_bytecode=True
sys.path.insert(0,'/tmp/trend45_admission_codex')
import numpy as np
import pandas as pd
import pytest
import proverka45 as P

@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
@pytest.mark.parametrize('key',['P','G','Gn','C','E','scale'])
def test_recorded_compare_rejects_nonfinite(key,bad):
 dates=np.array(['2020-01-02'],dtype='datetime64[D]')
 r={k:np.zeros((1,17)) for k in ['P','G','Gn','C','E']}
 r.update(dates=dates,M=np.ones((1,17),bool),scale=17/3)
 q=pd.DataFrame([dict(date=pd.Timestamp(dates[0]),ticker=t,pos=0.,g_close=0.,g_next=0.,cost=0.,entries=0.,scale=17/3) for t in P.TICKERS])
 col={'P':'pos','G':'g_close','Gn':'g_next','C':'cost','E':'entries','scale':'scale'}[key]
 q.loc[0,col]=bad
 with pytest.raises(ValueError):P.compare(r,q)
