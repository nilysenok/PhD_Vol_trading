"""Reproduce the original solver stop and verify a full local Newton step."""
import importlib.machinery,importlib.util,json
from pathlib import Path
import numpy as np,pandas as pd
import krug591 as a
p=Path(__file__).with_name('core591_initial.py.txt');loader=importlib.machinery.SourceFileLoader('old591',str(p));spec=importlib.util.spec_from_loader(loader.name,loader);old=importlib.util.module_from_spec(spec);loader.exec_module(old)
raw=a.read('2018-12-31');s,y,tp=a.training(raw,pd.Timestamp('2017-04-01'),1);rows=[]
for sig in ('O','A','C','J'):
 u=None if sig=='O' else s['U'][:,:,('A','C','J').index(sig)];prob=old.Problem(s['B'],u,s['active'],y,'M')
 try:
  beta,g,it=prob.solve();rows.append(dict(signal=sig,status='PASS',norm=g))
 except AssertionError as exc:
  tb=exc.__traceback__
  while tb.tb_next:tb=tb.tb_next
  norm,beta,it=tb.tb_frame.f_locals['best'];v,g,H=prob.value_grad_hess(beta);trial=beta-np.linalg.solve(H,g);v2,g2,_=prob.value_grad_hess(trial);n2=float(np.linalg.norm(g2))
  rows.append(dict(signal=sig,status='INITIAL_FAIL',norm=norm,iteration=it,beta=beta.tolist(),value=v,full_step_value=v2,full_step_norm=n2,objective_change=v2-v))
  assert n2<=1e-9,(sig,n2)
  print('REPRODUCED591',sig,norm,'full Newton residual',n2,'rounded objective change',v2-v,flush=True)
assert any(r['status']=='INITIAL_FAIL' for r in rows)
(a.R/'proverka/SOLVER_STOP_591.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
