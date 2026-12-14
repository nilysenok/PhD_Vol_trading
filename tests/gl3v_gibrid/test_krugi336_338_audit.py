from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd
import pytest
s=importlib.util.spec_from_file_location('audit336',Path(__file__).resolve().parents[2]/'docs/plany/gibrid/proverka/krugi336_338.py')
a=importlib.util.module_from_spec(s);s.loader.exec_module(a)


def notices():
 return pd.DataFrame({'id':[1,2,3,4],'timestamp':['2020-01-01T10:00','2020-01-01T11:00','2020-01-03T10:00','2020-01-03T11:00'],
      'isin':['ISIN']*4,'ref':['1','1','1','2'],'ticker':['A']*4,'code':['BIDS','BIDS','BIDS','TEND']})


def test_chain_dedup_known_next_day_and_separate_ref():
 p=notices();first=a.message_events(p,336);repeat=a.message_events(p,337)
 assert first.id.tolist()==[2,4] and repeat.id.tolist()==[3]
 assert first.known.tolist()==[pd.Timestamp('2020-01-02'),pd.Timestamp('2020-01-04')]
 shifted=a.message_events(p,338)
 np.testing.assert_array_equal(shifted.known.to_numpy(),first.known.to_numpy()+np.timedelta64(252,'D'))


def test_message_windows_and_no_backdating_from_future_update():
 p=notices();query=pd.DataFrame({'ticker':['A']*4,'date':pd.to_datetime(['2020-01-01','2020-01-02','2020-01-05','2020-01-24'])})
 #Isolate first ref to test exact21/22-day boundaries.
 events=a.message_events(p.loc[p.ref.eq('1')],336)
 expected=np.zeros((4,3));expected[1,0]=expected[2,1]=np.log(2)
 np.testing.assert_array_equal(a.event_features(query,events),expected)
 changed=pd.concat([p,p.iloc[:1].assign(id=5,timestamp='2020-02-01T10:00')],ignore_index=True)
 np.testing.assert_array_equal(a.event_features(query,a.message_events(changed,336)),a.event_features(query,a.message_events(p,336)))


def test_gate_prevents_real_inputs_before_admission():
 a.APPROVED=False
 with pytest.raises(AssertionError,match='admission'):a.require_gate()


def test_coverage_counts_exact_change_and_keeps_all_rows_in_denominator():
 p=pd.DataFrame({'x1':[1.,0.,0.],'x2':[0.,0.,1.],'x3':[0.,0.,0.],
    'rv':[2.,3.,4.],a.BASE:[1.]*3,'H':[1.,1.+1e-15,2.]})
 signal,changed,share,limit=a.signal_coverage(p,'H')
 assert signal==2 and changed==2 #A tiny nonzero difference counts exactly.
 r=np.array([2.,3.,4.]);loss=r-np.log(r)-1
 np.testing.assert_allclose([share,limit],[(loss[0]+loss[2])/loss.sum(),(loss[0]+loss[2])/3])


def test_strict_tp_boundary_and_future_labels_for_event_slopes():
 p=pd.DataFrame({'ticker':['A']*3,'date':pd.to_datetime(['2020-01-01','2020-01-04','2020-01-06']),
 'tp':pd.to_datetime(['2020-01-03','2020-01-04','2020-01-08']),'rv':[3.,4.,5.],'F':[1.]*3})
 x=np.array([[1.,0.,0.],[1.,1.,0.],[0.,1.,1.]])
 changed=p.copy();changed.loc[changed.tp.ge('2020-01-04'),'rv']*=1e6
 xx=x.copy();xx[2:]*=30
 for k in (5,22,63):
  B,beta=a.slopes.regression(p,x,k);other,bb=a.slopes.regression(changed,xx,k)
  assert B[1]!=0
  np.testing.assert_array_equal(B[:2],other[:2]);np.testing.assert_array_equal(beta[:2],bb[:2])
