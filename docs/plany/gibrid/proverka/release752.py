from pre752 import *
from core592 import base
def decide(L,G):
 z=load(D/'support752.csv').groupby(['branch','block','h']).active.min()
 res=[]
 gr=pd.DataFrame(G)
 for (br,h),q in pd.DataFrame(L).groupby(['branch','h']):
  tab=gr[(gr.branch==br)&(gr.h==h)&(gr.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
  for k in models:
   for c in 'ADM':
    flags=[];names=set(NAMES)
    for b,x in q.groupby('block',sort=False):
     a=x.set_index('rule')
     good=bool(z.at[(br,b,h)])
     for u in 'RO':
      name=u+k+c;ctl=['XP']+[u+k+r for r in ('CBGV' if c=='M' else 'CB')]
      good&=a.loss.loc[ctl].min()-a.loss[name]>1.e-12 and a.rmse[name]<=a.rmse.XP and a.mae[name]<=a.mae.XP
      if 'Q' not in b:names&=set(tab[(tab[ctl].min(1)-tab[name])>1.e-12].index)
     flags.append(good)
    wins=sum(flags[:-1])
    res.append(dict(branch=br,h=h,signal=k,law=c,wins=wins,outer=int(flags[-1]),names=len(names),passed=int(flags[-1] and 4*wins>=3*(len(flags)-1) and len(names)>=9)))
 return res
def accounting(daily,rule):
 ref='XP' if rule[-1] in 'BC0' else rule[:-1]+'B'
 p=daily[ref]-daily[rule]
 gain=fsum(p)
 flips=int(((gain*(gain-p)<0)&(abs(gain)>1.e-12)&(abs(gain-p)>1.e-12)).sum())
 return dict(ref=ref,gain=gain,dates=len(p),win=int((p>1.e-12).sum()),flips=flips)
def score(token):
 seal('PREFREEZE752.txt')
 assert (D/'AUDIT752_0.txt').read_text().endswith('PASS\n')
 assert load(D/'gate752.csv').passed.all()
 for meta,s,axes,f,y,v,c,r in inputs(token):
  if meta['h']==1:t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  eval0=y>0;count=eval0.sum(0)
  assert min(count)>0
  wt=1/(count*17)
  mask=np.where(eval0[:,:,None],y[:,:,None]/f,1.)
  q=mask-1-np.log(mask)
  dates,ids=np.unique(v[eval0],return_inverse=True)
  daily={}
  L=[];G=[];E=[];I=[]
  for j,rule in enumerate(rules):
   a=f[:,:,j];err=np.where(eval0,a-y,0.)
   tag=dict(**meta,rule=rule)
   loss=fsum((q[:,:,j]*wt).flat)
   daily[rule]=np.bincount(ids,weights=(q[:,:,j]*wt)[eval0])
   assert len(daily[rule])==len(dates) and abs(fsum(daily[rule])-loss)<1.e-13
   L.append(dict(**tag,loss=loss,mae=fsum((abs(err)*wt).flat),rmse=np.sqrt((err**2).sum(0)/count).mean(),days=len(s),zeros=(y==0).sum(),n=eval0.sum(),sha256=digest(a)))
   if j>=5:E.append(dict(**tag,**accounting(daily,rule)))
   if 'Q' in meta['block']:continue
   dq=(q[:,:,j]-q[:,:,0])*wt
   for name,groups in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
    groups=np.broadcast_to(groups,t.shape)
    for k in np.unique(groups):
     sel=(groups==k)&eval0
     if sel.any():G.append(dict(**tag,axis=name,key=str(k),n=sel.sum(),dq=fsum(dq[sel])))
  for code in 'RO':
   for k in models:
    b,g,z,m=[daily[code+k+c] for c in 'BGVM']
    x,u,w=fsum(b-g),fsum(b-z),fsum((g-m)+(z-b))
    assert abs(x+u+w-fsum(b-m))<1.e-13
    I.append(dict(**meta,base=code,signal=k,composition=x,value=u,interaction=w))
  yield meta,f,daily,L,G,E,I
def run():
 L=[];G=[];E=[];I=[];sha=hashlib.sha256();n=0;ds=hashlib.sha256();nd=0
 for meta,f,daily,l,g,e,i in score(sys.argv[1]):
  L.extend(l);G.extend(g);E.extend(e);I.extend(i)
  for j,r in enumerate(rules):
   a=f[:,:,j].astype('<f8',copy=False);sha.update(a.tobytes());n+=a.nbytes
   d=daily[r].astype('<f8',copy=False);ds.update(d.tobytes());nd+=d.nbytes
 assert sha.hexdigest() in (D/'PRE752_0.txt').read_text()
 assert len(L)==5022 and len(E)==4752 and len(I)==648
 for tag,rec in [('ledger',L),('effects',E),('interaction',I),('groups',G),('decision',decide(L,G))]:output(tag,rec)
 print('PASS',n,sha.hexdigest())
 print('DAILY',nd,ds.hexdigest())
if __name__=='__main__':run()
