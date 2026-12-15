from core730 import *
from pre728 import D,P,repo,archive,frozen,load,pd,subprocess,sha
card='docs/plany/gibrid/kartochki/K733_krug730.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','0759b1779:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'730.csv'),index=False,mode='x')
def coverage(meta,days,axes,cuts):
 m=mask(axes,days)
 for ix,_ in cuts:
  cut=days[ix]
  alt=mask([(d[d<cut],y[d<cut]) for d,y in axes],days[[ix]])
  for x,x0 in zip(alt,m):np.testing.assert_equal(x,x0[[ix]])
 good,d,donors,_=m
 start=np.datetime64(pd.Period(meta['block']).start_time,'D')
 rows=[]
 for i,name in enumerate(NAMES):
  sel=good[:,i]
  num=donors[sel,i].sum(1)
  t=d[sel,i]
  rows.append(dict(**meta,ticker=name,requests=len(days),ready=sel.sum(),dates=len(np.unique(t)),before=int((t<start).sum()),minimum=num.min() if len(num) else None,maximum=num.max() if len(num) else None))
 return rows,m
def run():
 frozen('SYNTH730.txt');frozen('PREFREEZE728.txt')
 assert '\nOK\n' in (D/'TEST730_0.txt').read_text()
 ref=load(D/'replay728.csv').set_index(['branch','block','h'])
 old=load(D/'support618.csv').set_index(['branch','block','h'])
 rows=[];cov=[];gate=[]
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,b=meta.values()
  if b=='2015Q1':memory={h:(set(),np.zeros(17,int)) for h in H}
  records,m=coverage(meta,days,axes,cuts);cov+=records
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
