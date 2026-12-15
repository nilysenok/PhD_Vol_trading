from core738 import *
from pre728 import D,P,repo,archive,frozen,load,pd,subprocess,sha
card='docs/plany/gibrid/kartochki/K741_krug738.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','9876cafcf:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'738.csv'),index=False,mode='x')
import hashlib
def paired():
 frozen('SYNTH738.txt');frozen('FREEZE735.txt')
 path=P/'early_735/profile.csv'
 assert path.read_bytes()==(D/'profile735.csv').read_bytes() and hashlib.sha256(path.read_bytes()).hexdigest()=='fa6fd0af6a31b68091bc10d6dc8a302ca7761da2abcf69e61ae80b23d9d40b2e'
 tab=load(path)
 beta=tab[(tab.part=='all')&(tab.spec=='main')].set_index('ticker').loc[list(NAMES)].b.to_numpy()/1.e6
 f=D/'signals736.csv'
 assert hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name in (D/'FREEZE736.txt').read_text()
 prev=load(f).set_index(['branch','s'])
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,b=meta.values()
  m,codes=derive(axes,days,beta)
  digest=hashlib.sha256(codes.tobytes()).hexdigest()
  old=prev.loc[br].loc[days.astype(str)].Z.to_numpy()
  all17=m[0].all(1)
  np.testing.assert_equal(all17,np.isfinite(old))
  np.testing.assert_allclose(m[-1][all17,0,9],old[all17]/289,atol=1.e-14,rtol=0.)
  print(br,b,'C=Z/289',all17.sum())
  cc=[]
  for ix,alt in cuts:
   pivot=days[ix]
   clipped=[(ds[ds<pivot],y[ds<pivot]) for ds,y in axes]
   mm,code=derive(clipped,days[[ix]],beta)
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
 frozen('SYNTH738.txt');frozen('PREFREEZE728.txt')
 assert '\nOK\n' in (D/'TEST738_0.txt').read_text()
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
