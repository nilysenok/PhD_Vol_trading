"""Own generated48 fixtures, fixed before producer API/source."""
import numpy as np
TICKERS=['AFLT','ALRS','HYDR','IRAO','LKOH','LSRG','MGNT','MOEX','MTLR','MTSS','NVTK','OGKB','PHOR','RTKM','SBER','TATN','VTBR']
def closes_from_returns(rr,start=100.):
 out=[float(start)]
 for r in rr:out.append(out[-1]*float(np.exp(r)))
 return np.asarray(out)
def top3_case():
 held=np.array([[True,True,True]+[False]*14]);roster=held.copy();mult=np.ones((1,17));qualified=np.zeros((1,17),bool);qualified[0,0]=True
 return held,mult,roster,qualified

def phase_clock():
 sessions=np.array(['2017-01-02','2017-01-03','2017-01-06','2017-01-09','2017-01-10','2017-01-13'],dtype='datetime64[D]')
 days=np.repeat(sessions,2);own=np.tile([0,1],len(sessions));keys=days.astype(np.int64)*64+own
 return dict(h4days=days,keys=keys,daily_index=np.repeat(np.arange(1,7),2),rsi=[30.,5.,20.,20.,20.,20.,20.],q=10,seat=np.ones(12,bool),entry_gate=[True]*12,index_good=np.array([False]+[True]*11))

def a_clock():
 daily=np.datetime64('2017-01-01')+np.arange(140).astype('timedelta64[D]');close=closes_from_returns([-.01]*60+[.01]*79)
 return dict(raw=np.array([True,True,True,False,True]),h4days=daily[[61,80,121,122,123]],ddays=daily,close=close,valid_pairs=np.ones((5,139),bool))

MA_CLOSED=np.array([4.,3.,2.,1.,2.,3.,4.,5.,4.,3.])
MA_EXPECTED=np.array([False,False,False,False,False,True,True,True,True,False])
RSI_RETURNS=[.02,-.01,-.02,.04]
EXPECTED_TIMER=np.array([True]*10+[False]*2)

def terminal_case(blocked):
 import oracle48 as O
 events=[];saved=[]
 for name,family,*_ in O.descriptors():
  events.append(dict(name=name,status='started'))
  if family in blocked:
   proof=dict(kind='ma_exit_unknown',held=True,comparison_valid=False) if family=='G48B' else dict(kind='cash_unknown',actual_cash_exposure=1.,pair_valid=False)
   events.append(dict(name=name,status='blocked_unit',reason='independent neededness fixture',proof=proof))
  else:saved.append(name);events.append(dict(name=name,status='completed',writes_before=1))
 return events,saved,list(saved)
