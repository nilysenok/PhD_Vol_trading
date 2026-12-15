from core731 import *
from pre728 import D,P,repo,archive,frozen,load,pd,subprocess,sha
card='docs/plany/gibrid/kartochki/K734_krug731.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','76f16ce20:'+card],cwd=D)
def write(tag,entries):pd.DataFrame(entries).to_csv(D/(tag+'731.csv'),index=False,mode='x')
def model():
 frozen('SYNTH731.txt');frozen('PREFREEZE728.txt')
 assert '\nOK\n' in (D/'TEST731_0.txt').read_text()
 ref=load(D/'replay728.csv').set_index(['branch','block','h'])
 cols=['branch','block','ticker','start','qP','vP']
 tab=load(P/'early_592/params.csv')[cols].set_index(cols[:3]).sort_index()
 for meta,days,z,parent,cuts,axes,raw in archive():
  br,b=meta.values()
  a=tab.loc[br,b].loc[list(NAMES)]
  args=a.qP.to_numpy(),a.vP.to_numpy(),a.start.to_numpy()
  ok,e,X,ab=replay(axes,days,*args)
  for j,h in enumerate(H):
   assert sha(z[0][:,:,j])==ref.at[(br,b,h),'sha']
   np.testing.assert_allclose(ab[h][ok],np.log(parent[h][:,:,1][ok]),rtol=0.,atol=1.e-9)
  for ix,_ in cuts:
   cut=days[ix]
   for ax in [[(d[d<cut],y[d<cut]) for d,y in axes],[(d,np.where(d>=cut,100.,y)) for d,y in axes]]:
    alt=replay(ax,days[[ix]],*args)
    for a0,b0 in zip(alt[:2],(ok,e)):np.testing.assert_equal(a0,b0[[ix]])
    for h in H:np.testing.assert_equal(alt[2][h],X[h][[ix]])
  yield meta,days,parent,axes,raw,ok,e,X
def run():
 old=load(D/'support618.csv').set_index(['branch','block','h'])
 rows=[];cov=[];gate=[]
 for meta,days,parent,axes,raw,ok,e,X in model():
  br,b=meta.values()
  start=np.datetime64(pd.Period(b).start_time,'D')
  if b=='2015Q1':memory={h:(set(),np.zeros(17,int),[set() for _ in CH],np.zeros((3,17),int)) for h in H}
  for h in H:
   y,v,use=target(axes,days,ok,h)
   dates,names,freq,count=memory[h];trained=(names>0).sum()
   assert not dates or max(dates)<days[0]
   personal=int((use&(y>0)).sum(0).min())
   available=eligible=None
   if 'Q' in b:
    available=int(old.at[(br,b,h),'active']);eligible=int(old.at[(br,b,h),'second'])
   for j,ch in enumerate(CH):
    g=X[h][:,:,j];strong=abs(g)>1.e-10
    current=strong.sum(0)
    active=len(dates)>=22 and trained==17 and personal>=1
    warm=len(dates)>=22 and trained==17 and len(freq[j])>=22 and count[j].min()>=2
    key=dict(**meta,h=h,signal=ch)
    rows.append(dict(**key,training_days=len(dates),trained=trained,personal=personal,active=int(active),available=available,eligible=eligible,dates=len(freq[j]),train_min=count[j].min(),current_min=current.min(),warm=int(warm),passed=int(active and warm and current.min()>=1)))
    for i,name in enumerate(NAMES):
     sel=ok[:,i];u=g[sel,i]
     cov.append(dict(**key,ticker=name,training=count[j,i],current=current[i],ready=len(u),before=int((e[sel,i]<start).sum()),mean=u.mean(),maximum=abs(u).max(),rms=np.sqrt(np.mean(u**2))))
    if 'Q' in b:
     freq[j].update(days[(use&strong).any(1)])
     count[j]+=(use&strong).sum(0)
   if 'Q' in b:
    assert np.all(v[use]<=days[-1]) and (v[use]>=days[0]).all()
    dates.update(days[use.any(1)]);names+=use.sum(0)
 for (br,h,ch),part in pd.DataFrame(rows).groupby(['branch','h','signal']):
  x=part.iloc[:-1];n=len(x);o=int(part.iloc[-1].passed)
  hits=x[['active','available','eligible','passed']].sum()
  gate.append(dict(branch=br,h=h,signal=ch,n=n,wins=int(hits.passed),outer=o,passed=int(4*hits.min()>=3*n and o)))
 for tag,rec in [('support',rows),('gate',gate),('coverage',cov)]:write(tag,rec)
 print(pd.DataFrame(gate))
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
