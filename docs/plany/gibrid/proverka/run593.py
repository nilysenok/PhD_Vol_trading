"""Independent K596 early experiment: own freeze before reference comparison."""
from pathlib import Path
import gzip,hashlib,json,subprocess,csv
import numpy as np,pandas as pd
import core593 as core,inputs593 as inp
ROOT=inp.ROOT;OUT=ROOT/'proverka';RULES=('B','R','T','L1','D1','L2','D2','L3','D3');PARENT={'L1':'R','D1':'R','L2':'R','D2':'R','L3':'T','D3':'T'}
COL={'L1':0,'D1':3,'L2':1,'D2':4,'L3':2,'D3':5};H=(1,5,22)
PARAM=[];NZ=[];FIT={};MODELS={};PRED={};FROZEN=[];LEDGER=[];GROUPS=[];EFFECT=[];SUPPORT=[]

def train(history,days,cut,h,branch):
 key=(branch,str(cut),h)
 if key in FIT:return FIT[key]
 grid=inp.query(history,days,h,True);use=grid['real']&grid['active']&grid['supported']&np.isfinite(grid['Y'])&(grid['Y']>=0)&(grid['tp']<np.datetime64(cut))
 use[:,inp.TICKERS.index('IRAO')] &= grid['tp'][:,inp.TICKERS.index('IRAO')]!=np.datetime64(inp.BAD)
 X={'R':grid['R'][use],'T':grid['T'][use]};z=grid['Y'][use]/grid['B'][use];model={}
 for rule in ('R','T'):
  beta,norm,iterations,halves=core.solve(X[rule],z);assert norm<=1e-9;model[rule]=beta
  PARAM.append(dict(branch=branch,cut=str(cut.date()),h=h,rule=rule,n=len(z),last_tp='' if not use.any() else str(pd.Timestamp(grid['tp'][use].max()).date()),norm=norm,iterations=iterations,halves=halves,**{f'b{i}':v for i,v in enumerate(beta)}))
 for rule in ('L1','D1','L2','D2','L3','D3'):
  parent=PARENT[rule];f=np.exp(np.einsum('ij,j->i',X[parent],model[parent],optimize=False));C=grid['C'][...,COL[rule]][use][:,None]
  beta,norm,iterations,halves=core.solve(C,z/f);assert norm<=1e-9;model[rule]=float(beta[0])
  PARAM.append(dict(branch=branch,cut=str(cut.date()),h=h,rule=rule,n=len(z),last_tp='' if not use.any() else str(pd.Timestamp(grid['tp'][use].max()).date()),norm=norm,iterations=iterations,halves=halves,b0=beta[0]))
  for j,ticker in enumerate(inp.TICKERS):NZ.append(dict(branch=branch,cut=str(cut.date()),h=h,rule=rule,ticker=ticker,n=int(use[:,j].sum()),nz=int((use[:,j]&(grid['C'][:,j,COL[rule]]!=0)).sum())))
 FIT[key]=model;return model


def issue(query,model):
 assert not any(c in query for c in ('Y','tp','real'))
 good=query['active']&query['supported'];base=query['B'];result={'B':base.copy()}
 for rule in ('R','T'):
  out=base.copy();signal=np.einsum('ij,j->i',query[rule][good],model[rule],optimize=False);out[good]=base[good]*np.exp(signal);result[rule]=out
 for rule in ('L1','D1','L2','D2','L3','D3'):
  parent=result[PARENT[rule]];contrast=query['C'][...,COL[rule]];out=parent.copy();act=good&(contrast!=0);out[act]=parent[act]*np.exp(model[rule]*contrast[act]);result[rule]=out
 for x in result.values():assert np.isfinite(x).all() and (x>0).all()
 return result


def score(truth,forecasts,branch,block,h):
 days=truth['days'];end=pd.Timestamp(block).date() if False else None
 start,end=(pd.Period(block,freq='Q').start_time,pd.Period(block,freq='Q').end_time.normalize()) if 'Q' in block else (pd.Timestamp(block+'-01-01'),pd.Timestamp(block+'-12-31'))
 valid=truth['real']&np.isfinite(truth['Y'])&(truth['Y']>0)&(truth['tp']>=np.datetime64(start))&(truth['tp']<=np.datetime64(end));counts=valid.sum(0);assert (counts>0).all()
 zeros=truth['real']&np.isfinite(truth['Y'])&(truth['Y']==0)&(truth['tp']>=np.datetime64(start))&(truth['tp']<=np.datetime64(end))
 w=np.zeros_like(truth['B']);w[valid]=np.broadcast_to(1/(17*counts),w.shape)[valid]
 values={};y=truth['Y'];safe=np.where(valid,y,1.)
 for rule in RULES:
  f=forecasts[rule];l=core.metric(safe,f);personal=np.array([l[valid[:,j],j].mean() for j in range(17)]);qlike=float(personal.mean());rmse=float(np.mean([np.sqrt(np.mean((y[valid[:,j],j]-f[valid[:,j],j])**2)) for j in range(17)]));mae=float(np.mean([np.mean(abs(y[valid[:,j],j]-f[valid[:,j],j])) for j in range(17)]));values[rule]=(l,personal)
  LEDGER.append(dict(branch=branch,block=block,h=h,rule=rule,qlike=qlike,rmse=rmse,mae=mae,n=int(valid.sum()),zeros=int(zeros.sum()),days=len(days)))
 if 'Q' not in block:
  for rule in RULES:
   delta=w*(values[rule][0]-values['B'][0]);parent=PARENT.get(rule,'B');difference=w*(values[rule][0]-values[parent][0]);C=np.zeros_like(y) if rule not in COL else truth['C'][...,COL[rule]];use=valid&(C!=0)
   for j,ticker in enumerate(inp.TICKERS):
    EFFECT.append(dict(branch=branch,block=block,h=h,rule=rule,ticker=ticker,n=int(valid[:,j].sum()),use=int(use[:,j].sum()),changed=int((valid[:,j]&(forecasts[rule][:,j]!=forecasts[parent][:,j])).sum()),qlike=values[rule][1][j],delta_parent=(values[rule][1]-values[parent][1])[j],delta_B=(values[rule][1]-values['B'][1])[j]))
   axes={'ticker':np.broadcast_to(np.array(inp.TICKERS)[None,:],y.shape),'month_s':np.broadcast_to(days.strftime('%Y-%m').to_numpy()[:,None],y.shape),'month_t':np.asarray(truth['tp']).astype('datetime64[M]').astype(str),'t':truth['t'].astype(str)}
   for axis,keys in axes.items():
    for key in np.unique(keys[valid]):
     take=valid&(keys==key);GROUPS.append(dict(branch=branch,block=block,h=h,rule=rule,axis=axis,key=str(key),n=int(take.sum()),dq=float(delta[take].sum()),dp=float(difference[take].sum())))
   for present in (0,1):
    take=valid&((C!=0)==bool(present));EFFECT.append(dict(branch=branch,block=block,h=h,rule=rule,ticker='M17',presence=present,n=int(take.sum()),use=int((use&take).sum()),changed=int((take&(forecasts[rule]!=forecasts[parent])).sum()),delta_parent=float(difference[take].sum()),delta_B=float(delta[take].sum())))
 return values


def run():
 assert subprocess.check_output(['git','branch','--show-current']).strip()==b'gl3-v-gibrid';assert inp.REPO.name=='PhD_Vol_trading_gl3v_gibrid'
 inp.HISTORY_ALLOWED=True
 for branch,year in [('full',2016),('test',2018)]:
  history=inp.read_history(f'{year}-12-31');all_days=pd.DatetimeIndex(sorted(set().union(*(set(s['dates']) for s in history.values()))));training=all_days[all_days>=pd.Timestamp('2014-10-01')]
  rows=[]
  for ticker,state in history.items():
   for i,rec in enumerate(state['rows']):rows.append(dict(**rec,**{f'x{j}':v for j,v in enumerate(state['raw'][i])}))
  pd.DataFrame(rows).to_csv(OUT/f'states593_{year}.csv',index=False,mode='x')
  blocks=list(map(str,pd.period_range('2015Q1',f'{year-1}Q4',freq='Q')))+[str(year)]
  for block in blocks:
   if 'Q' in block:start=pd.Period(block,freq='Q').start_time;end=pd.Period(block,freq='Q').end_time.normalize()
   else:start=pd.Timestamp(block+'-01-01');end=pd.Timestamp(block+'-12-31')
   days=all_days[(all_days>=start)&(all_days<=end)]
   for h in H:
    model=train(history,training,start,h,branch);query=inp.query(history,days,h,False);forecast=issue(query,model);MODELS[branch,block,h]=model
    for rule in RULES:
     p=forecast[rule];PRED[branch,block,h,rule]=(days,p);digest=hashlib.sha256(np.asarray(p,dtype='<f8').tobytes(order='C')).hexdigest();FROZEN.append(dict(branch=branch,block=block,h=h,rule=rule,days=len(days),rows=p.size,sha256=digest))
    # All nine whole vectors are frozen before labels are requested.
    truth=inp.query(history,days,h,True);score(truth,forecast,branch,block,h)
    for j,ticker in enumerate(inp.TICKERS):
     for rule in RULES:
      parent=PARENT.get(rule,'B');C=np.zeros(len(days)) if rule not in COL else query['C'][:,j,COL[rule]];SUPPORT.append(dict(branch=branch,block=block,h=h,rule=rule,ticker=ticker,n=len(days),active=int(query['active'][:,j].sum()),supported=int(query['supported'][:,j].sum()),use=int((C!=0).sum()),changed=int((forecast[rule][:,j]!=forecast[parent][:,j]).sum())))
    print('FROZEN593',branch,block,h,flush=True)
 for name,rows in [('freeze',FROZEN),('ledger',LEDGER),('params',PARAM),('nz',NZ),('effect',EFFECT),('groups',GROUPS),('support',SUPPORT),('input',inp.INPUT)]:pd.DataFrame(rows).to_csv(OUT/f'{name}593.csv',index=False,mode='x')
 print('OWN_FROZEN593',len(FROZEN),sum(x['rows'] for x in FROZEN),'no primary result read',flush=True)
 # Comparison is enabled only by root's prior notification, after own freeze.
 compare()


def compare():
 print('COMPARISON_PENDING593',flush=True)

if __name__=='__main__':run()
