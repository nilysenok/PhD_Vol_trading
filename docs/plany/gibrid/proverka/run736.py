from core736 import *
from run724 import source,periods,INPUT,load,pd,D,P,repo,subprocess,hashlib,frozen
card='docs/plany/gibrid/kartochki/K739_krug736.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d9a63d847:'+card],cwd=D)
def write(tag,entries):
 p=D/f'{tag}736.csv'
 buf=pd.DataFrame(entries).to_csv(index=False).encode()
 if p.exists():assert buf==p.read_bytes()
 else:
  with p.open('xb') as f:f.write(buf)
 print(tag,len(entries),hashlib.sha256(buf).hexdigest())
def export(row):
 return {k:(float(v) if isinstance(v,F) else v) for k,v in row.items()}
def mean(x):return sum(x,F(0))/len(x)
def assess(key,plans,data,train,start):
 n,_,shift,g=fit(data)
 t=dict(**key,n=n,shifted=shift,passedA=0,passedE=0)
 out=[];G=[];E=[];errors=[]
 if g:t.update(span=(max(g)-min(g))/2)
 for i,(p,w,bank,wide) in enumerate(plans):
  n0,last,_,g0=fit(train,i)
  if last is not None:assert last<start
  a=dict(**key,ticker=NAMES[i],ntrain=n0,last=str(last) if last is not None else '')
  if g:
   a.update(actual=g[i])
   if wide:
    delta,gn=gap(wide,g)
    a.update(gapG=delta,normG=gn)
    G.append(abs(gn))
  if g0:
   a.update(personal=dot(p,g0),average=sum(g0)/16,wrong=dot(w,g0))
   if g:errors.append(tuple(abs(a[f]-g[i]) for f in ('personal','average','wrong')))
   pair=envelope(bank,g0) if wide else None
   if pair:
    l,h,d,width=pair
    a.update(elo=name(l),ehi=name(h),ed=d,width=width)
    if g:
     e,en=gap(pair,g)
     a.update(gapE=e,normE=en)
     E.append(en)
  out.append(export(a))
 need=sum(bool(b[-1]) for b in plans)
 if G:
  assert len(G)==need
  t.update(G=mean(G),nonzero=sum(x!=0 for x in G))
 if E:
  plus=sum(x>0 for x in E)
  t.update(E=mean(E),plus=plus,passedE=int(len(E)==need and mean(E)>0 and 2*plus>need))
 if len(errors)==17:
  p,a,w=map(mean,zip(*errors))
  na=sum(x<y for x,y,z in errors);nw=sum(x<z for x,y,z in errors)
  t.update(errP=p,errA=a,errW=w,winA=na,winW=nw,passedA=int(p<min(a,w) and min(na,nw)>=9))
 return out,export(t)
def run():
 frozen('SYNTH736.txt');frozen('FREEZE735.txt')
 assert '\nOK\n' in (D/'TEST736_0.txt').read_text()
 path=P/'early_735/profile.csv'
 assert path.read_bytes()==(D/'profile735.csv').read_bytes() and hashlib.sha256(path.read_bytes()).hexdigest()=='fa6fd0af6a31b68091bc10d6dc8a302ca7761da2abcf69e61ae80b23d9d40b2e'
 tab=load(path)
 base=tab[(tab.part=='all')&(tab.spec=='main')].set_index('ticker').loc[list(NAMES)]
 coords=[(int(u.b),int(u.l)) for u in base.itertuples()]
 plans=setup(coords);menus=[];zs=[];rows=[];summary=[]
 for i,(p,w,bank,wide) in enumerate(plans):
  old=base.iloc[i]
  assert name(p)=='+'.join([old.j,old.k,old.h])
  entry=dict(ticker=NAMES[i],size=len(bank),main=name(p),rotated=name(w))
  if wide:entry.update(glo=name(wide[0]),ghi=name(wide[1]),gd=wide[2])
  menus.append(export(entry))
 for br,y in [('full',2016),('T2019',2018)]:
  ax,days,F0=source(y,br)
  z=signals(ax,days)
  zs.extend(dict(branch=br,s=str(s),Z=a) for s,a in zip(days,z))
  hist={h:[] for h in H}
  for period in periods(y):
   start=np.datetime64(period.start_time,'D');end=np.datetime64(period.end_time,'D')
   use=np.flatnonzero((days>=start)&(days<=end));s=days[use]
   for j in [use[0],use[-1]]:
    cut=days[j]
    axes=[(ds[ds<cut],rv[ds<cut]) for ds,rv in ax]
    assert signals(axes,days[[j]])==[z[j]]
   for k,h in enumerate(H):
    obs=samples(ax,s,F0[use,:,k],[z[i] for i in use],h)
    r,t=assess(dict(branch=br,block=str(period),h=h),plans,obs,hist[h],start)
    rows+=r;summary.append(t)
    if 'Q' in str(period):hist[h]+=obs
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 assert pd.DataFrame(INPUT).to_csv(index=False).encode()==src.read_bytes()
 for tag,v in [('menus',menus),('signals',zs),('slopes',rows),('summary',summary)]:write(tag,v)
 print(pd.DataFrame(summary).groupby(['branch','h'])[['passedE','passedA']].sum())
 print('PASS')
if __name__=='__main__':run()
