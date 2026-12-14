"""Exhaustive numerical identity on frozen CHOICE, no evaluation reads."""
from pathlib import Path
import importlib.util
import json
import hashlib
import numpy as np
import pandas as pd
s=importlib.util.spec_from_file_location('checked360',Path(__file__).with_name('krugi360_362.py'))
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def audit():
 rows=[]
 for period in ('full','T2019'):
  hs=m.choice()[period]
  for h,rounds in hs.items():
   for n,item in rounds.items():
    T=[];valid=[]
    for ticker,states in item['table'].items():
     C0,P0,S0=states['-1']
     for g,(C1,P1,S1) in states.items():
      T.append([C0+P0*S0,C1+P0*S0,C1+P1*S0,C1+P1*S1]);valid.append(int(g)<= (2 if int(n)==360 else 3))
    T=np.asarray(T);original=np.log(T[:,1:]/T[:,:-1]);corrected=m.log_steps(T);same=T[:,3]==T[:,0];valid=np.array(valid)
    np.testing.assert_array_equal(corrected[~same],original[~same])
    np.testing.assert_array_equal(corrected[same].sum(axis=1),0.)
    changes=np.any(corrected!=original,axis=1)
    rows.append(dict(period=period,h=int(h),round=int(n),active=item['active'],table_rows=len(T),equal_rows=int(same.sum()),changed_rows=int(changes.sum()),valid_state_rows=int(valid.sum()),valid_state_changes=int((changes&valid).sum()),active_valid_changes=int((changes&valid).sum()) if item['active'] else 0,non_equal_bit_changes=int((corrected[~same]!=original[~same]).sum()),same_max_abs_sum=float(abs(corrected[same].sum(axis=1)).max(initial=0.))))
 out=pd.DataFrame(rows);out.to_csv(m.ROOT/'proverka/LOG_STEPS_360_362.csv',index=False)
 print(out.to_string(index=False));print('PASS all18 choices',len(out),'rows',int(out.table_rows.sum()),'changed',int(out.changed_rows.sum()),'active valid changed',int(out.active_valid_changes.sum()))
 # Static comparison of implementation expression: author module is not imported.
 author=m.ROOT.parents[2]/'models_v2/gl3v/gibrid/krug360_362.py'
 source=author.read_text();start=source.index('def log_steps(');end=source.index('\n\ndef ',start+1)
 body=source[start:end];assert 'np.log(t[:,1:]/t[:,:-1])' in body and 't[:,3]==t[:,0]' in body and '-(x[same,0]+x[same,1])' in body
 print('Author expression statically agrees; SHA256',hashlib.sha256(body.encode()).hexdigest())

if __name__=='__main__':audit()
