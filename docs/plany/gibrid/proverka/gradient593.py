from io593 import store_csv
"""Independent actual gradient and strong-convex certificates, early K596 only."""
import numpy as np,pandas as pd
import restore593 as restore,inputs593 as inp
P=inp.ROOT/'proverka'
def run():
 own=pd.read_csv(P/'params593.csv',float_precision='round_trip');main=pd.read_csv(inp.ROOT/'early_593/params.csv',float_precision='round_trip');main.branch=main.branch.replace({'T2019':'test'});main['cut']=main.block.map(lambda s:str((pd.Period(s,freq='Q').start_time if 'Q' in s else pd.Timestamp(s+'-01-01')).date()));cert=[]
 for branch,year in [('full',2016),('test',2018)]:
  history=restore.history(year);days=pd.DatetimeIndex(sorted(set().union(*(set(v['dates']) for v in history.values()))));days=days[days>=pd.Timestamp('2014-10-01')]
  for cut,h in own[own.branch.eq(branch)][['cut','h']].drop_duplicates().itertuples(index=False,name=None):
   q=inp.query(history,days,h,True);use=q['real']&q['active']&q['supported']&np.isfinite(q['Y'])&(q['Y']>=0)&(q['tp']<np.datetime64(cut));j=inp.TICKERS.index('IRAO');use[:,j]&=q['tp'][:,j]!=np.datetime64(inp.BAD)
   X={'R':q['R'][use],'T':q['T'][use]};z=q['Y'][use]/q['B'][use];records={}
   for label,table in [('own',own),('main',main)]:
    model={};norms={}
    for rule in ['R','T','L1','D1','L2','D2','L3','D3']:
     row=table[table.branch.eq(branch)&table.cut.eq(cut)&table.h.eq(h)&table.rule.eq(rule)].iloc[0];dim=23 if rule=='R' else (25 if rule=='T' else 1);beta=np.array([row[f'b{i}'] for i in range(dim)])
     if rule in ('R','T'):matrix=X[rule];ratio=z
     else:
      parent='T' if rule.endswith('3') else 'R';idx={'L1':0,'D1':3,'L2':1,'D2':4,'L3':2,'D3':5}[rule];matrix=q['C'][...,idx][use][:,None];ratio=z*np.exp(-np.sum(X[parent]*model[parent][None,:],axis=1))
     signal=np.sum(matrix*beta[None,:],axis=1);level=ratio*np.exp(-signal);gradient=np.sum(matrix*(1-level)[:,None],axis=0)/17+22*beta;norm=float(np.linalg.norm(gradient));assert norm<=1e-9,(label,branch,cut,h,rule,norm)
     model[rule]=beta;norms[rule]=norm;cert.append(dict(branch=branch,cut=cut,h=h,rule=rule,input=label,n=len(z),norm=norm))
    records[label]=(model,norms)
   for rule in records['own'][0]:
    a=records['own'][0][rule];b=records['main'][0][rule];bound=(records['own'][1][rule]+records['main'][1][rule])/22+1e-11*(1+abs(b));assert (abs(a-b)<=bound).all()
   print('GRAD593',branch,cut,h,flush=True)
 out=pd.DataFrame(cert);store_csv(out,P/'GRADIENT593.csv',index=False);print('PASS864 independently recomputed gradients and432 strong-convex comparisons, maxnorm',out.norm.max(),flush=True)
if __name__=='__main__':run()
