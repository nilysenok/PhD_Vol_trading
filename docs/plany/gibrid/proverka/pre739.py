from core739 import *
from pre728 import D,P,repo,archive,frozen,load,pd,subprocess,sha
card='docs/plany/gibrid/kartochki/K742_krug739.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','2773e6063:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'739.csv'),index=False,mode='x')
import hashlib
def jumps(y):
 assert y in (2016,2018)
 path=repo.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
 cond=[('date','>=',pd.Timestamp(2014,1,1)),('date','<',pd.Timestamp(y+1,1,1)),('ticker','in',list(NAMES))]
 X=pd.read_parquet(path,columns=['ticker','date','rv','jump','bv'],filters=cond).sort_values(['ticker','date']).reset_index(drop=True)
 ref=pd.read_csv(P/'g006/parts/a558/sources.csv');ref=ref[ref.end==f'{y}-12-31'].set_index('ticker')
 assert set(X.ticker)==set(NAMES) and X.date.dt.year.between(2014,y).all() and not X.duplicated(['ticker','date']).any()
 for name in NAMES:
  frame=X[X.ticker==name]
  value=hashlib.sha256(pd.util.hash_pandas_object(frame,index=False).to_numpy().tobytes()).hexdigest()
  assert value==ref.loc[name,'source_sha']
 return [(X[X.ticker==i].date.to_numpy(dtype="datetime64[D]"),X[X.ticker==i].jump.to_numpy()) for i in NAMES]
def paired():
 frozen('SYNTH739.txt');frozen('FREEZE735.txt')
 path=P/'early_735/profile.csv'
 assert path.read_bytes()==(D/'profile735.csv').read_bytes() and hashlib.sha256(path.read_bytes()).hexdigest()=='fa6fd0af6a31b68091bc10d6dc8a302ca7761da2abcf69e61ae80b23d9d40b2e'
 tab=load(path)
 beta=tab[(tab.part=='all')&(tab.spec=='main')].set_index('ticker').loc[list(NAMES)][['b','l']].to_numpy()/1.e6
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,b=meta.values()
  if b=='2015Q1':J=jumps(2016 if br=='full' else 2018)
  for (ds,_),(ds0,_) in zip(axes,J):np.testing.assert_equal(ds,ds0[:len(ds)])
  vals=[v[:len(ds)] for (ds,_),(_,v) in zip(axes,J)]
  m,codes=derive(axes,days,beta,vals)
  digest=hashlib.sha256(codes.tobytes()).hexdigest()
  cc=[]
  for ix,alt in cuts:
   pivot=days[ix]
   clipped=[(ds[ds<pivot],y[ds<pivot]) for ds,y in axes]
   mm,code=derive(clipped,days[[ix]],beta,[v[:len(ds)] for (ds,_),v in zip(clipped,vals)])
   np.testing.assert_equal(code,codes[[ix]])
   for a,b0 in zip(mm,m):np.testing.assert_equal(a,b0[[ix]])
   cc.append((ix,alt,mm))
  yield meta,days,z,parent,cc,axes,raw,m,digest
def coverage(meta,days,m):
 good,d,num=m[:3]
 start=np.datetime64(pd.Period(meta['block']).start_time,'D')
 rows=[]
 for i,name in enumerate(NAMES):
  sel=good[:,i]
  n=num[sel,i]
  t=d[sel,i]
  rows.append(dict(**meta,ticker=name,requests=len(days),ready=sel.sum(),dates=len(np.unique(t)),before=int((t<start).sum()),minimum=n.min() if len(n) else None,maximum=n.max() if len(n) else None))
 return rows
def run():
 frozen('SYNTH739.txt');frozen('PREFREEZE728.txt')
 assert '\nOK\n' in (D/'TEST739_0.txt').read_text()
 ref=load(D/'replay728.csv').set_index(['branch','block','h'])
 old=load(D/'support618.csv').set_index(['branch','block','h'])
 rows=[];cov=[];gate=[];masks=[]
 for meta,days,z,parent,cuts,axes,raw,m,digest in paired():
  masks.append(dict(**meta,sha256=digest))
  br,b=meta.values()
  if b=='2015Q1':memory={h:(set(),np.zeros(17,int)) for h in H}
  records=coverage(meta,days,m);cov+=records
  for j,h in enumerate(H):
   assert sha(z[0][:,:,j])==ref.at[(br,b,h),'sha']
   y,v,use=target(axes,days,m[0],h)
   if b=='2015Q1' and h==22:
    i=list(NAMES).index('IRAO')
    print(br,'IRAO Q1 h22',use[:,i].sum(),days[use[:,i]],v[use[:,i],i])
   dates,names=memory[h];trained=(names>0).sum()
   assert not dates or max(dates)<days[0]
   personal=int((use&(y>0)).sum(0).min())
   available=eligible=None
   if 'Q' in b:
    available=int(old.at[(br,b,h),'active']);eligible=int(old.at[(br,b,h),'second'])
   rows.append(dict(**meta,h=h,training_days=len(dates),trained=trained,personal=personal,active=int(len(dates)>=22 and trained==17 and personal>=1),available=available,eligible=eligible))
   if 'Q' in b:
    assert np.all(v[use]<=days[-1]) and (v[use]>=days[0]).all()
    dates.update(days[use.any(1)]);names+=use.sum(0)
 for (br,h),part in pd.DataFrame(rows).groupby(['branch','h']):
  x=part.iloc[:-1];n=len(x);o=int(part.iloc[-1].active)
  hits=x[['active','available','eligible']].sum()
  gate.append(dict(branch=br,h=h,n=n,wins=int(hits.active),outer=o,passed=int(4*hits.min()>=3*n and o)))
  print(br,h,hits.to_dict(),int(x[['active','available','eligible']].min(1).sum()))
 for tag,rec in [('support',rows),('gate',gate),('coverage',cov),('masks',masks)]:write(tag,rec)
 print(pd.DataFrame(gate))
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
