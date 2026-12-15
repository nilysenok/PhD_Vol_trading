from core712 import *
from run711 import D,repo,P,INPUT,read,axis,subprocess,load,seal
card='docs/plany/gibrid/kartochki/K715_krug712.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','e0e9c9f2c:'+card],cwd=D)
def summarize(g,p,who,ds=None):
 if ds is not None:
  _,j,n=np.unique(ds,return_inverse=True,return_counts=True)
  W=1./n[j]/len(n) if len(n) else np.array([])
 else:W=np.full(sum(who),1/sum(who)) if any(who) else np.array([])
 def avg(x):return fsum(W*x[who]) if len(W) else np.nan
 out={tag.lower()+'_'+ext:avg(y) for tag,arr in g.items() for ext,y in zip(('lo','hi'),arr)}
 out['price']=avg(p)
 return out
def one(br,ax,y):
 annual=sample(ax,y,br)
 for tag,x in annual.items():
  frozen=load(D/f'{tag}711.csv')
  pd.testing.assert_frame_equal(pd.DataFrame(x),frozen[frozen.branch==br].reset_index(drop=True),check_dtype=False,check_exact=True)
 summary=[];names=[];daily=[];gate=[]
 sup=pd.DataFrame(annual['support'])
 for b,h,ch,bank,F,sha,key,xs in blocks(ax,y):
  hdr=dict(branch=br,block=b,h=h,channel=ch)
  active,q,c,k,pred=bank
  past=sup[(sup.block==b)&(sup.h==h)&(sup.channel==ch)&(sup['mode']=='bounds')]
  np.testing.assert_equal(c.sum(1),past.pairs.to_numpy())
  if past.usable.min()>0:assert active==past.active.min()
  a,i,u,x,z=key
  assert sha==shaF(F)
  g,p,l=gaps(z,F[a,i]);valid=np.ones(len(u),bool)
  count=0
  for j,name in enumerate(NAMES):
   mask=i==j
   scores=summarize(g,p,mask)
   names.append(dict(**hdr,ticker=name,n0=c[j,0],n1=c[j,1],shift=pred[j,1,1]-pred[j,0,1],pairs=mask.sum(),**scores))
   count+=int(scores['qp_lo']>1.e-10)
  ds,j,n=np.unique(u,return_counts=True,return_inverse=True)
  limits=summarize(g,p,valid,u)
  lo,hi=g['QP']
  if len(ds):
   dd=np.stack([np.bincount(j,weights=w)/n for w in (lo,hi,p,l)],1)
   np.testing.assert_allclose(dd[:,0],dd[:,3]-dd[:,2],rtol=0,atol=1.e-14)
   np.testing.assert_allclose(dd.mean(0)[:3],[limits[t] for t in ('qp_lo','qp_hi','price')],rtol=0,atol=1.e-14)
   for day,(y0,y1,price,_) in zip(ds,dd):daily.append(dict(**hdr,date=str(day),qp_lo=y0,qp_hi=y1,price=price))
  summary.append(dict(**hdr,active=active,requests=xs.size,pairs=len(x),missing=xs.size-len(x),unknown_x=(x==2).sum(),unknown_z=(z==2).sum(),dates=len(ds),forecast_sha=sha,pair_sha=digest(np.column_stack((x,z))),**limits,names=count,win=int(limits['qp_lo']>1e-10)))
 tab=pd.DataFrame(summary)
 for (h,ch),g in tab.groupby(['h','channel']):
  out=g.iloc[-1];n=len(g)-1;wins=g.win.iloc[:-1].sum()
  gate.append(dict(branch=br,h=h,channel=ch,n=n,wins=wins,outer=int(out.win),names=int(out.names),passed=int(out.win and out.names>=9 and 4*wins>=3*n)))
 return dict(summary=summary,names=names,daily=daily,gate=gate)
if __name__=='__main__':
 seal('FREEZE711.txt');seal('SYNTH712.txt')
 assert (D/'GUARD712.txt').read_text().endswith('PASS 18/18\n')
 assert '\nOK\n' in (D/'TEST712_0.txt').read_text()
 runs=[]
 for b,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if runs:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  prev=raw;runs.append(one(b,axis(raw),y))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 for tag in runs[0]:
  x=pd.DataFrame(runs[0][tag]+runs[1][tag]);print(tag,len(x))
  if tag=='gate':print(x.to_string(index=False))
  x.to_csv(D/(tag+'712.csv'),index=False,mode='x')
 print('PASS')
