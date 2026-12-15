"""K560 independent civil calendar, known price endpoints and QLIKE models.
No author implementation imports; early prefixes only until separate permission.
"""
import argparse
from functools import lru_cache
import calendar as civil
import numpy as np
import pandas as pd
import krug548 as earlier
from krug548 import ROOT,DATA,TICKERS,K,H,BAD,loss,load,control,compact519,INPUTS,CLOCK_SOURCES,COMPONENT_SOURCES,decomposition,standard,standardize
from krug522 import audit
from krug547 import optimize,projected
OUT=ROOT/'proverka/early_557'
EARLY_APPROVED=False
FINAL_APPROVED=False
RAW={};COEF=[];SOURCES=[];NUMERICAL=[];CERT=[]
FIELDS=['timestamp','open','high','low','close','volume']
# W dimensionality is intentionally not fixed until the specification ambiguity is resolved.
W=[]
EXTRA=['q','q0','q0absx','pq','p0q0','p0q0absx','z','z0absx']
PLANS={'U':(), 'J':('q','q0'),'P5':('q',),'V5':('z',),'P22':('q','q0','q0absx'),'V22':('q','q0','z0absx'),'P63':('q','q0','q0absx','pq','p0q0','p0q0absx'),'V63':('q','q0','q0absx','pq','p0q0')}
FEATURES=[]

def boundary(dates,placebo=False):
 d=pd.DatetimeIndex(dates);end=d.to_period('M').to_timestamp('M');week=end.weekday
 last=end-pd.to_timedelta(np.where(week==5,1,np.where(week==6,2,0)),unit='D')
 if placebo:last-=pd.Timedelta(days=7)
 return (d==last).astype(float)

def calendar_features(axis,h,queries):
 axis=pd.DatetimeIndex(axis);dates=pd.DatetimeIndex(queries)
 assert axis.is_monotonic_increasing and axis.is_unique
 assert h in H
 # Count only observed personal date pairs whose endpoint is already strictly before t.
 target=axis[h:];origin=axis[:-h];u=(target-origin).days.to_numpy();g=(target-axis[h-1:-1]).days.to_numpy();dow=origin.weekday.to_numpy()
 counts=np.zeros((8,1));gs=np.zeros(8);freq=0.;n=0;cursor=0
 rows=[]
 for t in dates:
  assert not rows or t>=dates[len(rows)-1]
  while cursor<len(target) and target[cursor]<t:
   k=int(dow[cursor]);du=int(u[cursor])
   if du>=counts.shape[1]:counts=np.pad(counts,((0,0),(0,du+1-counts.shape[1])))
   counts[k,du]+=1;counts[7,du]+=1;gs[k]+=g[cursor];gs[7]+=g[cursor]
   freq+=boundary([target[cursor]])[0];n+=1;cursor+=1
  b=t+pd.offsets.BDay(h);q=boundary([b])[0];z=boundary([b],True)[0]
  same=(b.year,b.month)==(t.year,t.month)
  if n:
   k=t.weekday();nk=counts[k].sum();weight=(counts[k]+counts[7]/n)/(nk+1)
   shifted=t+pd.to_timedelta(np.arange(counts.shape[1]),unit='D');flag=boundary(shifted);own=(shifted.year==t.year)&(shifted.month==t.month)
   p=float(np.sum(weight*flag));p0=float(np.sum(weight*flag*own));pg=(gs[k]+gs[7]/n)/(nk+1);f0=freq/n
  else:p=p0=pg=f0=np.nan
  rows.append(dict(date=t,q=q,q0=q*same,z=z,z0=z*same,p=p,p0=p0,Pg=pg,f0=f0,b=b,history=n))
 return pd.DataFrame(rows).set_index('date')

def daily(table):
 t=table.copy();date=t.timestamp.dt.normalize();minute=(t.timestamp-date).dt.total_seconds()/60
 t=t.loc[minute.between(600,1100)].copy();t['date']=t.timestamp.dt.normalize();t['late']=(t.timestamp-t.date).dt.total_seconds().ge(1080*60)
 t['turn']=t.close*t.volume;t['energy']=np.log(t.close/t.open)**2;t['body']=np.log(t.close/t.open)
 records=[]
 for d,q in t.groupby('date',sort=True):
  late=q.late.to_numpy();T=q.turn.sum();E=q.energy.sum();has=late.any()
  records.append(dict(date=d,price=q.close.iloc[-1],T=T,Uc=q.loc[late,'turn'].sum()/T if has and T>0 else np.nan,Ec=q.loc[late,'energy'].sum()/E if has and E>0 else np.nan,rc=q.loc[late,'body'].sum() if has else np.nan))
 return pd.DataFrame(records,columns=['date','price','T','Uc','Ec','rc']).set_index('date')

def read_raw(end):
 assert (EARLY_APPROVED and end in ('2016-12-31','2018-12-31')) or (FINAL_APPROVED and end in ('2019-12-31','2025-12-31','2026-02-03')),'Authorized prefixes only'
 earlier.old.EARLY_APPROVED=EARLY_APPROVED;earlier.old.FINAL_APPROVED=FINAL_APPROVED
 raw=earlier.old.read_raw(end);profiles={}
 refs=pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
 for name in TICKERS:
  file=audit.PEER/'moex_discovery/data/dataset_final/01_stocks/candles_10m'/(name+'.parquet')
  t=audit.read(file,FIELDS,end);norm=t.astype({k:'float64' for k in FIELDS[1:]}).copy();norm.timestamp=norm.timestamp.astype('datetime64[ns]');norm.insert(0,'ticker',name);norm=norm.sort_values('timestamp').reset_index(drop=True)
  known=refs.loc[(end,name)];sha=audit.sha(norm);assert len(norm)==known.rows and sha==known.sha256
  SOURCES.append(dict(end=end,ticker=name,rows=len(norm),sha256=sha));profiles[name]=daily(t)
 setup(raw,profiles);return raw

def setup(raw,profiles):
 prices=pd.concat({name:profiles[name].price for name in TICKERS},axis=1).sort_index()
 prices=prices.loc[np.isfinite(prices).all(axis=1)&prices.gt(0).all(axis=1)]
 rv=raw.pivot(index='date',columns='ticker',values='rv').reindex(columns=TICKERS)
 RAW[id(raw)]=dict(profiles=profiles,common=prices,rv=rv,axes={name:pd.DatetimeIndex(raw.loc[raw.ticker.eq(name),'date']) for name in TICKERS})


def drift(raw,dates):
 context=RAW[id(raw)];price=context['common'];axis=price.index;rows=[]
 irao=context['axes']['IRAO'];breaks=irao[irao==BAD]
 for t in pd.DatetimeIndex(dates):
  start=t.to_period('M').start_time;i=axis.searchsorted(start,side='left')-1;j=axis.searchsorted(t,side='left')-1
  valid=i>=0 and j>=0 and i!=j and axis[j]>=start
  if valid and len(breaks):valid=not bool(((breaks>axis[i])&(breaks<=axis[j])).any())
  if valid:
   r=np.log(price.iloc[j].to_numpy()/price.iloc[i].to_numpy());x=r-(r.sum()-r)/16;l=(axis[j]-axis[i]).days
  else:x=np.zeros(17);l=0
  rows.extend(dict(date=t,ticker=name,x=x[k],a=int(valid),l=l) for k,name in enumerate(TICKERS))
 return pd.DataFrame(rows)

W=['logB','logRV','market','logT','Uc','x','absx','a','l','dom','days','sinmonth','cosmonth','Pg',*[f'dow_t{j}' for j in range(1,7)],*[f'dow_b{j}' for j in range(1,7)]]
FEATURES=W+EXTRA
assert len(W)==26

def append(raw,q):
 c=RAW[id(raw)];out=q.copy();new=pd.DataFrame(index=q.index,columns=FEATURES+['p','p0','z0','f0','history','b'],dtype=float)
 known_drift=drift(raw,pd.DatetimeIndex(q.date.unique()).sort_values()).set_index(['date','ticker'])
 for (name,h),ids in q.groupby(['ticker','h']).indices.items():
  if h not in H:continue
  axis=c['axes'][name];query=q.date.iloc[ids];pos=axis.searchsorted(query,side='left')-1
  cal=calendar_features(axis,h,pd.DatetimeIndex(query.unique()).sort_values()).reindex(query).reset_index(drop=True)
  rawdrift=known_drift.reindex(pd.MultiIndex.from_arrays([query,np.repeat(name,len(ids))]))
  x=rawdrift.x.to_numpy();a=rawdrift.a.to_numpy();l=rawdrift.l.to_numpy()
  outvalues=np.full((len(ids),len(FEATURES)),np.nan)
  B=q.B.to_numpy()[ids];ready=(pos>=0)&(B>0)&(cal.history.to_numpy()>0)
  rows=np.flatnonzero(ready)
  if len(rows):
   d=axis[pos[ready]];stats=c['profiles'][name].reindex(d);rv=c['rv'].reindex(d);other=rv.drop(columns=name)
   market=np.log(other.where(other>0)).mean(axis=1).to_numpy();market[~(np.isfinite(other).all(axis=1)&other.gt(0).all(axis=1))]=np.nan
   validrv=rv[name].where(rv[name]>0).to_numpy();turn=stats['T'].to_numpy();ownuc=stats.Uc.to_numpy()
   vals=[np.log(B[ready]),np.log(validrv),market,np.log(np.where(turn>0,turn,np.nan)),ownuc,x[ready],abs(x[ready]),a[ready],l[ready],query.iloc[ready].dt.day.to_numpy(),query.iloc[ready].dt.days_in_month.to_numpy(),np.sin(2*np.pi*(query.iloc[ready].dt.month.to_numpy()-1)/12),np.cos(2*np.pi*(query.iloc[ready].dt.month.to_numpy()-1)/12),cal.Pg.to_numpy()[ready]]
   tdow=query.iloc[ready].dt.weekday.to_numpy();bdow=pd.to_datetime(cal.b.iloc[ready]).dt.weekday.to_numpy()
   vals.extend((tdow==j).astype(float) for j in range(1,7));vals.extend((bdow==j).astype(float) for j in range(1,7))
   qq=cal.q.to_numpy()[ready];q0=cal.q0.to_numpy()[ready];p=cal.p.to_numpy()[ready];p0=cal.p0.to_numpy()[ready];zz=cal.z.to_numpy()[ready];z0=cal.z0.to_numpy()[ready]
   vals.extend([qq,q0,q0*abs(x[ready]),p-qq,p0-q0,(p0-q0)*abs(x[ready]),zz,z0*abs(x[ready])])
   outvalues[rows]=np.column_stack(vals)
   outvalues[rows[d==BAD]]=np.nan
  for j,feature in enumerate(FEATURES):new.iloc[ids,new.columns.get_loc(feature)]=outvalues[:,j]
  for field in ('p','p0','z0','f0','history'):new.iloc[ids,new.columns.get_loc(field)]=cal[field].to_numpy()
  # Keep the deterministic calendar and drift available even when RV/B support is absent.
  for field,values in [('q',cal.q),('q0',cal.q0),('z',cal.z),('x',x),('absx',abs(x)),('a',a),('l',l)]:new.iloc[ids,new.columns.get_loc(field)]=np.asarray(values)
  new['b']=new['b'].astype(object);new.iloc[ids,new.columns.get_loc('b')]=cal.b.to_numpy()
 return out.assign(**{col:new[col].to_numpy() for col in new})

def pairs(raw):return append(raw,earlier.old.pairs(raw))
def attach(raw,q):return append(raw,earlier.old.attach(raw,q))

def design(values,params,duplicate):
 T=np.column_stack([standardize(x,p) for x,p in zip(values.T,params)])
 T[:,duplicate]=0.;return T

def subset(X,rule):return X[:,[0,*range(1,len(W)+1),*(FEATURES.index(n)+1 for n in PLANS[rule])]]

def normalize(values):
 duplicate=np.zeros(values.shape[1],bool)
 for j in range(values.shape[1]):duplicate[j]=np.all(values[:,j]==values[0,j]) or any(np.array_equal(values[:,j],values[:,k]) for k in range(j))
 par=np.array([standard(x) for x in values.T]);T=design(values,par,duplicate);center=T.mean(axis=0)
 return par,center,duplicate,np.column_stack([np.ones(len(values)),T-center])

def model_columns(rule):return W+list(PLANS[rule])

@lru_cache(None)
def primary_coefficients():
 assert FINAL_APPROVED and (ROOT/'krug_557/REZ.csv').is_file()
 return pd.read_csv(ROOT/'deep_557/COEF.csv',float_precision='round_trip').set_index(['cut','h','ticker','model'],verify_integrity=True).sort_index()

def solve(q,context):
 y=q.rv.to_numpy()/q.B.to_numpy();coeff={};maxpg=0.
 for name in PLANS:
  values=q[model_columns(name)].to_numpy();par,center,duplicate,X=normalize(values)
  b,pg=optimize(X,y,np.ones(len(y)));assert np.max(abs(b))<=1 and pg<=1e-9
  maxpg=max(maxpg,pg);coeff[name]=(par,center,duplicate,b)
  if FINAL_APPROVED:
   recorded=primary_coefficients().loc[(context['cut'],context['h'],context['ticker'],name)]
   source_b=recorded[[f'b{j}' for j in range(len(b))]].to_numpy(float);checked=projected(X,y,np.ones(len(y)),source_b)
   rec=dict(**context,model=name,n=len(q),pg_own=pg,reported=recorded.pg,pg_author=checked,max_beta=float(abs(b-source_b).max()),structural_zeros=int(duplicate.sum()))
   CERT.append(rec)
   assert recorded.n==len(q) and max(checked,recorded.pg)<=1e-9 and np.max(abs(source_b))<=1,rec
   assert not b[np.flatnonzero(duplicate)+1].any() and not source_b[np.flatnonzero(duplicate)+1].any()
  COEF.append(dict(**context,model=name,n=len(q),pg=pg,**{f'b{j}':v for j,v in enumerate(b)}))
 return coeff,maxpg


def fit(p,cut):
 base=earlier.legacy_fit(p,cut);eligible=p.tp.lt(cut)&p.B.gt(0)&p.rv.ge(0)&np.isfinite(p.rv)&p.h.gt(0)&~(p.ticker.eq('IRAO')&p.tp.eq(BAD))
 z=p.loc[eligible&np.isfinite(p[FEATURES]).all(axis=1)];active={};counts={};grouped=z.groupby(['h','ticker']).indices
 assert z.tp.lt(cut).all()
 for h in H:
  for name in TICKERS:
   ids=grouped.get((h,name),[]);counts[h,name]=len(ids);context=dict(cut=str(pd.Timestamp(cut).date()),h=h,ticker=name)
   if len(ids)>=22:active[h,name]=solve(z.iloc[ids],context)
   else:
    for model in PLANS:COEF.append(dict(**context,model=model,n=len(ids)))
 return base,active,counts

def decide(q,model):
 legacy,active,counts=model;D=earlier.controls(q,legacy)[1];result=np.repeat(D[:,None],8,axis=1);available=np.zeros(len(q),bool)
 values=q[FEATURES].to_numpy()
 for key,ids in q.groupby(['h','ticker']).indices.items():
  if key not in active:continue
  use=ids[np.isfinite(values[ids]).all(axis=1)&(q.B.to_numpy()[ids]>0)]
  if not len(use):continue
  coeff,pg=active[key];B=q.B.to_numpy()[use];v={}
  for name,(par,center,duplicate,b) in coeff.items():
   X=np.column_stack([np.ones(len(use)),design(q.iloc[use][model_columns(name)].to_numpy(),par,duplicate)-center])
   v[name]=B*np.exp(np.einsum('ij,j->i',X,b))
  result[use]=np.column_stack([v['U'],v['J'],v['P5'],v['P22'],v['P63'],v['V5'],v['V22'],v['V63']]);available[use]=True
 return result[:,2:5],D,result[:,0],result[:,1],result[:,5:],available

def calendar_table(raw,year):
 rows=[];context=RAW[id(raw)]
 for name in TICKERS:
  axis=context['axes'][name]
  for h in H:
   t=axis[:-h];tp=axis[h:];use=(t.year==year)&(tp.year==year)
   q=attach(raw,control.features(raw,pd.DataFrame(dict(ticker=name,date=t[use],h=h))));tp=tp[use];known=q.history.gt(0).to_numpy();q=q.loc[known];tp=tp[known];event=boundary(tp)
   rows.append(dict(h=h,ticker=name,n=len(q),hits=int(event.sum()),brier_q=float(np.mean((q.q.to_numpy()-event)**2)) if len(q) else np.nan,brier_p=float(np.mean((q.p.to_numpy()-event)**2)) if len(q) else np.nan,brier_f0=float(np.mean((q.f0.to_numpy()-event)**2)) if len(q) else np.nan,qx=int((q.q0*abs(q.x)>0).sum()),px=int((q.p0*abs(q.x)>0).sum()),false=int(((q.p.to_numpy()>0)&(event==0)).sum())))
 return rows

def mechanism(raw,year):
 context=RAW[id(raw)];records=[]
 for h in H:
  for month in range(1,13):
   last=pd.Timestamp(year,month,civil.monthrange(year,month)[1]);target=last-pd.Timedelta(days=max(0,last.weekday()-4));placebo=target-pd.Timedelta(days=7)
   values=[];good=True
   for tp in (target,placebo):
    if tp==BAD:good=False;break
    origins=[]
    for name in TICKERS:
     axis=context['axes'][name];j=axis.searchsorted(tp)
     if j>=len(axis) or axis[j]!=tp or j<h:good=False;break
     t=axis[j-h]
     if t.year!=year or t.month!=month:good=False;break
     origins.append(t)
    if not good:break
    q=drift(raw,pd.DatetimeIndex(origins).unique().sort_values()).set_index(['date','ticker']).reindex(pd.MultiIndex.from_arrays([origins,TICKERS]))
    stats=pd.DataFrame([context['profiles'][name].reindex([tp]).iloc[0][['Uc','Ec','rc']].to_numpy() for name in TICKERS],columns=['Uc','Ec','rc'])
    if not np.isfinite(stats).all().all() or not q.a.eq(1).all():good=False;break
    rc=stats.rc.to_numpy();reverse=-q.x.to_numpy()*(rc-(rc.sum()-rc)/16)
    values.append(np.array([stats.Uc.mean(),stats.Ec.mean(),reverse.mean()]))
   effect=values[0]-values[1] if good else np.full(3,np.nan)
   records.append(dict(h=h,month=f'{year}-{month:02}',uc=effect[0],ec=effect[1],reverse=effect[2]))
 return records

def early():
 assert EARLY_APPROVED and not FINAL_APPROVED
 OUT.mkdir(exist_ok=True);rows=[];diagnostics=[];parts=[];cal=[];mech=[]
 for branch,train_end,year in [('full',2015,2016),('T2019',2017,2018)]:
  raw=read_raw(f'{year}-12-31');p=pairs(raw)
  for record in calendar_table(raw,year):cal.append(dict(branch=branch,**record))
  for record in mechanism(raw,year):mech.append(dict(branch=branch,**record))
  blocks=[(str(q),q.start_time,q.end_time.normalize()) for q in pd.period_range('2015Q1',f'{train_end}Q4',freq='Q')]
  blocks.append((str(year),pd.Timestamp(f'{year}-01-01'),pd.Timestamp(f'{year}-12-31')))
  for block,start,end in blocks:
   model=fit(p,start);z=p.loc[p.date.between(start,end)&p.tp.between(start,end)&p.B.gt(0)&p.rv.ge(0)&p.h.gt(0)]
   for h in H:
    q=z.loc[z.h.eq(h)&z.rv.gt(0)];x,D,U,J,v,ok=decide(q,model);rates=np.column_stack([q.B,D,J,U,x,v]);scores=pd.DataFrame(loss(q.rv.to_numpy()[:,None],rates)).groupby(q.ticker.to_numpy()).mean().mean()
    for j,k in enumerate(K):rows.append(dict(branch=branch,block=block,h=h,k=k,n=len(q),names=q.ticker.nunique(),zeros=int((z.h.eq(h)&z.rv.eq(0)).sum()),base=scores[0],model=scores[j+4],delta=scores[j+4]-scores[0],control=scores[1],v0=scores[2],diagonal=scores[3],unbounded=scores[j+7]))
    if block==str(year):
     for j,rule in zip((1,3,4,5,6),['C','I','P5','P22','P63']):parts.append(dict(branch=branch,h=h,rule=rule,**decomposition(q,rates[:,j])))
     for name in TICKERS:
      key=h,name;own=q.ticker.eq(name).to_numpy();available=own&ok;pg=model[1][key][-1] if key in model[1] else 0.
      for j,k in enumerate(K):diagnostics.append(dict(branch=branch,h=h,ticker=name,k=k,n=model[2][key],available=int(available.sum()),changed=int((abs(np.log(x[available,j]/U[available]))>1e-12).sum()),pg=pg))
   print('EARLY557',branch,block,flush=True)
 for name,table in [('validation',rows),('diagnostics',diagnostics),('decomposition',parts),('calendar',cal),('mechanism',mech),('sources',SOURCES),('coef',COEF),('inputs',INPUTS)]:pd.DataFrame(table).to_csv(OUT/f'{name}.csv',index=False)

def predict(q,model):
 V,D,U,J,v,available=decide(q,model)
 return V,D,U,np.repeat(q.B.notna().to_numpy()[:,None],3,axis=1),np.log(V/U[:,None])


@lru_cache(None)
def final_history(period):
    assert FINAL_APPROVED and (ROOT/'krug_557/REZ.csv').is_file(),'Wait for separate final-period signal'
    end={'full':'2025-12-31','T2019':'2019-12-31','extended':'2026-02-03'}[period]
    raw=read_raw(end)
    return raw,pairs(raw)



BASE='H152_P22'


@lru_cache(None)
def registered_model(period,cutoff):
    assert FINAL_APPROVED and (ROOT/'krug_557/REZ.csv').is_file()
    return fit(final_history(period)[1],cutoff)


def levels(raw,p,query,U,period):
    q=attach(raw,control.features(raw,query[['ticker','date','h']]))
    X=np.repeat(np.asarray(U,float)[:,None],3,axis=1)
    ready=np.zeros_like(X,dtype=bool)
    quarters=q.date.dt.to_period('Q')
    initial=pd.Period('2019Q1' if period=='T2019' else '2017Q1')
    frozen=pd.Timestamp('2018-01-01' if period=='T2019' else '2016-01-01')
    for quarter in quarters.unique():
        idx=np.flatnonzero(quarters.eq(quarter))
        cutoff=frozen if quarter==initial else quarter.start_time
        V,_,_,_,_=predict(q.iloc[idx],registered_model(period,cutoff))
        ok=np.isfinite(V)&(V>0)
        assert np.array_equal(ok.all(axis=1),q.B.iloc[idx].notna().to_numpy())
        X[idx]=np.where(ok,V,X[idx])
        ready[idx]=ok
    return X,ready


NUMERICAL=[]
def mixture(base,X,ready,j):
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    F=(base.C*(base.M*(.75*U+.25*X[:,j])+base.D)).to_numpy()
    F[~ready]=base[BASE].to_numpy()[~ready]
    beta=np.zeros_like(X)
    beta[ready,j]=.25*base.C.to_numpy()[ready]*base.M.to_numpy()[ready]
    B=np.log(F/base[BASE].to_numpy())
    return F,B,beta


@lru_cache(None)
def forecasts(period,h,n=557):
    assert FINAL_APPROVED and n==557
    base=previous.source.stream(period,h)
    raw,history=final_history(period)
    U=(base.w*base.f_harj+(1-base.w)*base.L).to_numpy()
    X,ready=levels(raw,history,base.assign(h=h),U,period)
    out={}
    for j,k in enumerate(K):
        rule=f'P{k}';name=f'H557_{rule}'
        p=base.copy();F,B,beta=mixture(base,X,ready[:,j],j)
        p[['x1','x2','x3']]=X;p[['b1','b2','b3']]=beta;p['B']=B;p[name]=F
        saved=compact519.read(DATA/f'krug_557/{name}_{period}_h{h}.parquet')
        for col in ('x1','x2','x3','b1','b2','b3','B',name):
            np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14,err_msg=col)
        np.testing.assert_array_equal(F[~ready[:,j]],base[previous.BASE].to_numpy()[~ready[:,j]])
        np.testing.assert_array_equal(beta[~ready[:,j]],0.)
        NUMERICAL.append(dict(period=period,h=h,k=k,n=len(p),ready=int(ready[:,j].sum()),max_dx=float(abs(X-saved[['x1','x2','x3']].to_numpy()).max()),max_dB=float(abs(B-saved.B).max()),max_dforecast=float(abs(F-saved[name]).max())))
        out[rule]=p
    return out


def audit_final():
    assert FINAL_APPROVED and (ROOT/'krug_557/REZ.csv').is_file(),'Wait for separate final-period signal'
    global previous
    previous=load('krug507');rules=('P5','P22','P63')
    previous.metrics.old.RULES[557]=rules
    previous.metrics.audit(557,predict=forecasts,rules=rules,extra_columns=(previous.BASE,'x1','x2','x3','b1','b2','b3','B'))
    previous.core.binding.RULES[557]=rules;previous.core.binding.retained_baseline(557);previous.metrics.old.rmse_comparison(557)
    for rule in rules:previous.metrics.old.benchmark_tables(557,rule)
    rows=[]
    for h in (1,5,22):
        p=forecasts('T2019',h)['P22']
        for j in (1,2,3):rows.append(dict(h=h,channel=f'x{j}',mean_x=float(abs(p[f'x{j}']).mean()),mean_abs=float(abs(p[f'x{j}']*p[f'b{j}']).mean())))
    own=pd.DataFrame(rows).set_index(['h','channel']).sort_index();other=pd.read_csv(ROOT/'deep_557/CHANNELS.csv').set_index(['h','channel']).sort_index()
    pd.testing.assert_index_equal(own.index,other.index);np.testing.assert_allclose(own,other[['mean_x','mean_abs']],rtol=1e-12,atol=1e-14)
    pd.DataFrame(NUMERICAL).to_csv(ROOT/'proverka/NUMERICS_557.csv',index=False)
    pd.DataFrame(INPUTS).to_csv(ROOT/'proverka/INPUTS_557.csv',index=False)
    pd.DataFrame(COEF).to_csv(ROOT/'proverka/COEF_557.csv',index=False)
    pd.DataFrame(CERT).to_csv(ROOT/'proverka/KKT_FINAL_557.csv',index=False)
    pd.DataFrame(SOURCES).to_csv(ROOT/'proverka/GRID_SOURCES_557.csv',index=False)
    pd.DataFrame(CLOCK_SOURCES).to_csv(ROOT/'proverka/SOURCES_557.csv',index=False)
    pd.DataFrame(COMPONENT_SOURCES).to_csv(ROOT/'proverka/COMPONENT_SOURCES_557.csv',index=False)
    print('557 CHANNELS PASS; separate method fallbacks verified',flush=True)



if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--early-approved',action='store_true');parser.add_argument('--final-approved',action='store_true');args=parser.parse_args()
    EARLY_APPROVED=args.early_approved;FINAL_APPROVED=args.final_approved
    if FINAL_APPROVED:audit_final()
    else:early()
