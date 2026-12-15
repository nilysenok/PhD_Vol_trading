"""Synthetic only. Neither external files nor author implementation are read."""
import importlib.util
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
spec=importlib.util.spec_from_file_location('independent_s16',Path(__file__).with_name('audit.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

def raw(times,finishes=None,prices=None):
 b=pd.DatetimeIndex(times)
 e=b+pd.Timedelta(minutes=9,seconds=59) if finishes is None else pd.DatetimeIndex(finishes)
 return pd.DataFrame(dict(begin=b.strftime('%Y-%m-%d %H:%M:%S'),end=e.strftime('%Y-%m-%d %H:%M:%S'),close=np.ones(len(b)) if prices is None else prices))

def full(date='2016-01-05'):
 return raw(pd.date_range(date+' 10:00',periods=51,freq='10min'))

def test_filter_physical_both_ends(tmp_path):
 r=raw(['2013-12-31 23:50','2014-01-01 10:00','2016-12-31 23:50','2017-01-01 10:00','2026-03-02 10:00'],['2014-01-01 00:01','2013-12-31 23:59','2017-01-01 00:01','2017-01-01 10:09','2026-03-02 10:09'])
 valid=full().iloc[:1];source=pd.concat([r,valid],ignore_index=True)
 p=tmp_path/'synthetic.parquet';pq.write_table(pa.Table.from_pandas(source,preserve_index=False),p)
 a=m.read_prefix(p,'2016-12-31')
 pd.testing.assert_frame_equal(a.reset_index(drop=True),valid.reset_index(drop=True))

def test_filter_pushdown_contract():
 calls=[]
 class Result:
  def to_pandas(self):calls.append('materialize');return full().iloc[:0]
 def reader(path,**kwargs):
  calls.append(kwargs)
  assert kwargs==dict(columns=['begin','end','close'],filters=[('begin','>=','2014-01-01'),('end','>=','2014-01-01'),('begin','<','2017-01-01'),('end','<','2017-01-01')])
  return Result()
 m.read_prefix('synthetic','2016-12-31',reader=reader)
 assert len(calls)==2 and calls[1]=='materialize'
 for end in ('2026-03-01','2026-11-10','2026-02-04','2017-12-31'):
  with pytest.raises(AssertionError):m.read_prefix('synthetic',end,reader=reader)
 assert len(calls)==2

def test_boundary_grid():
 r=raw(['2016-01-05 09:50','2016-01-05 10:00','2016-01-05 10:10','2016-01-05 10:20','2016-01-05 10:30:01','2016-01-05 18:20','2016-01-05 18:30'],['2016-01-05 09:59','2016-01-05 10:00','2016-01-05 10:20','2016-01-05 10:29:59','2016-01-05 10:39','2016-01-05 18:29:59','2016-01-05 18:39'])
 g=m.grid(r,'2016-12-31');assert list(g.slot)==[0,2,50]
 s=m.market_summary(r,g,'2016-12-31','test');assert s['adjacent']==s['equal']==s['full_days']==0

@pytest.mark.parametrize('bad',[0.,-1.,np.inf,np.nan])
def test_price_failure(bad):
 r=full();r.loc[0,'close']=bad
 with pytest.raises(AssertionError):m.grid(r,'2016-12-31')

def test_duplicate_failure():
 r=full()
 with pytest.raises(AssertionError):m.grid(pd.concat([r,r.iloc[:1]]),'2016-12-31')

def test_wrong_end_failure():
 r=raw(['2016-01-05 10:00'],['2016-01-05 09:59'])
 with pytest.raises(AssertionError):m.grid(r,'2016-12-31')
 r=raw(['2016-01-05 10:00'],['2016-01-06 09:59'])
 with pytest.raises(AssertionError):m.grid(r,'2016-12-31')

@pytest.mark.parametrize('col', ['begin','end'])
def test_postfilter_guard(col):
 r=full();r.loc[0,col]='2026-03-02 10:00:00'
 with pytest.raises(AssertionError):m.grid(r,'2026-02-03')
 r.loc[0,col]='2013-12-31 10:00:00'
 with pytest.raises(AssertionError):m.grid(r,'2026-02-03')

def test_full_missing_and_equal():
 a=full();g=m.grid(a,'2016-12-31');s=m.market_summary(a,g,'2016-12-31','test')
 assert s['slots']==51 and s['full_days']==s['days']==1
 assert s['adjacent']==s['equal']==50
 missing=m.grid(a.drop(index=25),'2016-12-31');s=m.market_summary(a,missing,'2016-12-31','test')
 assert s['slots']==50 and s['full_days']==0 and s['adjacent']==48
 c,f=m.common_summary([g,missing,g],'2016-12-31')
 assert c['days']==1 and c['full_days']==0 and f[48]['days']==1
 assert len(f)==51 and f[0]['days']==0

def test_zero_common_on_union_and_no_overnight():
 a=m.grid(full('2016-01-05'),'2016-12-31');b=m.grid(full('2016-01-06'),'2016-12-31')
 c,f=m.common_summary([a,b,a],'2016-12-31')
 assert c['days']==2 and c['full_days']==0 and f[0]['days']==2 and not c['first_full']
 joined=pd.concat([a.iloc[[-1]],b.iloc[[0]]],ignore_index=True)
 s=m.market_summary(full(),joined,'2016-12-31','test');assert s['adjacent']==0

def test_empty():
 a=full().iloc[:0];g=m.grid(a,'2016-12-31')
 s=m.market_summary(a,g,'2016-12-31','test');c,f=m.common_summary([g,g,g],'2016-12-31')
 assert s['raw_rows']==s['slots']==s['full_days']==s['days']==0
 assert s['first_full']==s['last_full']==c['first_full']==c['last_full']==''
 assert all(row['days']==0 for row in f) and c['days']==0
 assert m.grid_sha(g)==hashlib.sha256(b'').hexdigest()

def test_grid_sha_exact_hex_and_order():
 r=raw(['2016-01-05 10:10','2016-01-05 10:00'],prices=[2.,1.])
 g=m.grid(r,'2016-12-31')
 expected=b'2016-01-05|0|0x1.0000000000000p+0\n2016-01-05|1|0x1.0000000000000p+1\n'
 assert m.grid_sha(g)==hashlib.sha256(expected).hexdigest()
 assert m.normalized_sha(r)==hashlib.sha256(pd.util.hash_pandas_object(r,index=False).to_numpy().tobytes()).hexdigest()
 assert m.normalized_sha(r)!=m.normalized_sha(r.iloc[::-1])

def test_nesting_values():
 a=full();b=pd.concat([a,full('2018-01-01')],ignore_index=True)
 m.nested(a,b,'2016-12-31')
 b.loc[0,'close']=2.
 with pytest.raises(AssertionError):m.nested(a,b,'2016-12-31')

def test_no_history_without_admission():
 with pytest.raises(AssertionError):m.run(False)
