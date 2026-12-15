from core733 import *
from pre728 import D,P,repo,archive,frozen,load,pd,subprocess,sha
card='docs/plany/gibrid/kartochki/K736_krug733.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','6432ff7ed:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'733.csv'),index=False,mode='x')
from run732 import collect,INPUT,BARS,hashlib
def paired():
 frozen('SYNTH733.txt');frozen('FREEZE732.txt')
 old=load(D/'masks732.csv').set_index(['branch','block'])
 ref=load(P/'early_732/masks.csv').set_index(['branch','block'])
 pd.testing.assert_frame_equal(old,ref,check_exact=True)
 inputs=[];BARS.clear()
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,b=meta.values()
  if b=='2015Q1':
   saved=INPUT.copy();INPUT.clear()
   cal,px,own=collect(2016 if br=='full' else 2018)
   inputs.extend(INPUT);INPUT[:]=saved
  for (ds,y),d in zip(axes,own):np.testing.assert_equal(ds,d[d<=days[-1]])
  m,codes=derive(cal,px,axes,days)
  assert hashlib.sha256(codes.astype('<u4').tobytes()).hexdigest()==ref.at[(br,b),'sha256']
  cc=[]
  for ix,alt in cuts:
   pivot=days[ix];j=cal<pivot
   clipped=[(ds[ds<pivot],y[ds<pivot]) for ds,y in axes]
   mm,code=derive(cal[j],px[j],clipped,days[[ix]])
   np.testing.assert_equal(code,codes[[ix]])
   for a,b0 in zip(mm,m):np.testing.assert_equal(a,b0[[ix]])
   cc.append((ix,alt,mm))
  yield meta,days,z,parent,cc,axes,raw,m
 for tag,x in [('source',inputs),('bars',BARS)]:
  ref=D/(tag+'636.csv')
  assert hashlib.sha256(ref.read_bytes()).hexdigest()+'  '+ref.name in (D/'SHA636.txt').read_text()
  assert pd.DataFrame(x).to_csv(index=False).encode()==ref.read_bytes()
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
 frozen('SYNTH733.txt');frozen('PREFREEZE728.txt')
 assert '\nOK\n' in (D/'TEST733_0.txt').read_text()
 ref=load(D/'replay728.csv').set_index(['branch','block','h'])
 old=load(D/'support618.csv').set_index(['branch','block','h'])
 rows=[];cov=[];gate=[]
 for meta,days,z,parent,cuts,axes,raw,m in paired():
  br,b=meta.values()
  if b=='2015Q1':memory={h:(set(),np.zeros(17,int)) for h in H}
  records=coverage(meta,days,m);cov+=records
  for j,h in enumerate(H):
   assert sha(z[0][:,:,j])==ref.at[(br,b,h),'sha']
   y,v,use=target(axes,days,m[0],h)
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
 for tag,rec in [('support',rows),('gate',gate),('coverage',cov)]:write(tag,rec)
 print(pd.DataFrame(gate))
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
