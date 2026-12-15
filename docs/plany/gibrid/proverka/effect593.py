from io593 import store_csv
"""Independent K596 conditional effects and prespecified per-branch decisions."""
import numpy as np,pandas as pd
import restore593 as restore,inputs593 as inp
P=inp.ROOT/'proverka';KEY=['branch','block','h','rule']
def run():
 forecasts,history,queries=restore.restore();effects=[]
 parents={'L1':'R','D1':'R','L2':'R','D2':'R','L3':'T','D3':'T'};columns={'L1':0,'D1':3,'L2':1,'D2':4,'L3':2,'D3':5}
 for (branch,block,h),q in queries.items():
  truth=inp.query(history[branch],q['days'],h,True);start=pd.Period(block,freq='Q').start_time if 'Q' in block else pd.Timestamp(block+'-01-01');end=pd.Period(block,freq='Q').end_time.normalize() if 'Q' in block else pd.Timestamp(block+'-12-31');y=truth['Y'];valid=truth['real']&np.isfinite(y)&(y>0)&(truth['tp']>=np.datetime64(start))&(truth['tp']<=np.datetime64(end));counts=valid.sum(0);w=np.broadcast_to(1/(17*counts),y.shape)
  for rule,parent in parents.items():
   child=forecasts[branch,block,h,rule][1];base=forecasts[branch,block,h,parent][1];C=q['C'][...,columns[rule]];present=C!=0;ratio=np.where(valid,y,1.)/child;ratio0=np.where(valid,y,1.)/base;delta=w*((ratio-np.log(ratio)-1)-(ratio0-np.log(ratio0)-1));use=valid&present;absent=valid&~present
   assert np.array_equal(child[~present],base[~present]);assert np.count_nonzero(delta[absent])==0
   effects.append(dict(branch='T2019' if branch=='test' else branch,block=block,h=h,rule=rule,n=int(valid.sum()),use=int(use.sum()),changed=int((valid&(child!=base)).sum()),dq=float(delta[valid].sum()),zero=float(delta[absent].sum())))
 own=pd.DataFrame(effects).set_index(KEY).sort_index();main=pd.read_csv(inp.ROOT/'early_593/effect.csv',float_precision='round_trip').set_index(KEY).sort_index();pd.testing.assert_index_equal(own.index,main.index)
 for col in ['n','use','changed']:np.testing.assert_array_equal(own[col],main[col])
 for col in ['dq','zero']:np.testing.assert_allclose(own[col],main[col],rtol=1e-10,atol=1e-11)
 
 file=P/'EFFECT593_SEPARATE.csv'
 if file.exists():pd.testing.assert_frame_equal(own,pd.read_csv(file,float_precision='round_trip').set_index(KEY).sort_index())
 else:own.to_csv(file)
 print('PASS324 conditional effect rows, absence ofC gives exact parent, exact changed counts',flush=True)
 ledger=pd.read_csv(P/'ledger593.csv',float_precision='round_trip');ledger.branch=ledger.branch.replace({'test':'T2019'});ledger=ledger.set_index(KEY).qlike
 personal=pd.read_csv(P/'effect593.csv',float_precision='round_trip');personal=personal[personal.ticker.ne('M17')];personal.block=personal.block.astype(str);personal.branch=personal.branch.replace({'test':'T2019'});decision=[]
 for branch,year,needed in [('full','2016',3),('T2019','2018',9)]:
  for h in (1,5,22):
   for k in (1,2,3):
    child=f'L{k}';parent='T' if k==3 else 'R';alt=f'D{k}';g=ledger.xs((branch,h),level=['branch','h']);blocks=g.index.get_level_values('block').unique();win={b:all(g.loc[b,child]<g.loc[b,r]-1e-10 for r in ['B',parent,alt]) for b in blocks};wins=sum(v for b,v in win.items() if 'Q' in b);outer=win[year];paper=personal[personal.branch.eq(branch)&personal.block.eq(year)&personal.h.eq(h)&personal.rule.eq(child)];names=int(paper.delta_parent.lt(-1e-10).sum());decision.append(dict(branch=branch,h=h,signal=k,wins=wins,outer=outer,names=names,passed=bool(outer and wins>=needed and names>=9)))
 out=pd.DataFrame(decision).set_index(['branch','h','signal']).sort_index();ref=pd.read_csv(inp.ROOT/'early_593/decision.csv').set_index(out.index.names).sort_index();pd.testing.assert_frame_equal(out,ref);store_csv(out,P/'DECISION593.csv');assert not out.passed.any();print('PASS18 prespecified decisions,0 passed, all mechanisms fail adoption in both early branches',flush=True)
if __name__=='__main__':run()
