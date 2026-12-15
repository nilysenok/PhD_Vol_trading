from core717 import *
from run716 import D,repo,P,INPUT,read,axis,subprocess,load,seal
card='docs/plany/gibrid/kartochki/K720_krug717.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','3b03b4f3e:'+card],cwd=D)
def summarize(g,who,ds,x,J):
 u,j,n=np.unique(ds[who],return_inverse=True,return_counts=True)
 W=1./n[j]/len(n) if len(n) else np.array([])
 out=dict(pairs=int(who.sum()),dates=len(u),unknown_x=int((x[who]==2).sum()),unknown_j=int((~np.isin(J[who],[1,2,4,8])).sum()))
 out.update({k:fsum(W*t[who]) if len(W) else np.nan for k,t in g.items()})
 return out
def one(br,ax,y):
 annual=run(ax,y,br)
 for tag,x in annual.items():
  frozen=load(D/f'{tag}716.csv')
  pd.testing.assert_frame_equal(pd.DataFrame(x),frozen[frozen.branch==br].reset_index(drop=True),check_dtype=False,check_exact=True)
 summary=[];names=[];daily=[];gate=[]
 sup=pd.DataFrame(annual['support'])
 for b,h,ch,active,F,sha,key in blocks(ax,y):
  hdr=dict(branch=br,block=b,h=h,channel=ch)
  past=sup[(sup.block==b)&(sup.h==h)&(sup.channel==ch)]
  if past.usable.min()>0:assert active==past.active.min()
  a,i,u,x,J=key
  assert sha==hashlib.sha256(F.astype('<f8').tobytes()).hexdigest()
  g=loss(F[a,i],J)
  if ch=='A':assert not g['dir_lo'].any() and not g['dir_hi'].any()
  count=0
  for j,name in enumerate(NAMES):
   mask=i==j
   scores=summarize(g,mask,u,x,J)
   names.append(dict(**hdr,ticker=name,**scores))
   count+=int(min(scores['qp_lo'],scores['gp_lo'])>1.e-10)
  ds,j,n=np.unique(u,return_counts=True,return_inverse=True)
  limits=summarize(g,np.ones(len(u),bool),u,x,J)
  if len(ds):
   dd={k:np.bincount(j,weights=w)/n for k,w in g.items() if '_' in k or k=='price'}
   for k,v in dd.items():assert abs(v.mean()-limits[k])<1.e-12
   for pos,day in enumerate(ds):daily.append(dict(**hdr,date=str(day),**{k:v[pos] for k,v in dd.items()}))
  summary.append(dict(**hdr,active=active,requests=F.shape[0]*17,absent=F.shape[0]*17-len(x),forecast_sha=sha,pair_sha=digest(np.column_stack((x,J))),**limits,names=count,win=int(min(limits['qp_lo'],limits['gp_lo'])>1e-10)))
 tab=pd.DataFrame(summary)
 for (h,ch),g in tab.groupby(['h','channel']):
  out=g.iloc[-1];n=len(g)-1;wins=g.win.iloc[:-1].sum()
  gate.append(dict(branch=br,h=h,channel=ch,n=n,wins=wins,outer=int(out.win),names=int(out.names),passed=int(out.win and out.names>=9 and 4*wins>=3*n)))
 return dict(summary=summary,names=names,daily=daily,gate=gate)
if __name__=='__main__':
 seal('FREEZE716.txt');seal('SYNTH717.txt')
 assert (D/'GUARD717.txt').read_text().endswith('PASS 18/18\n')
 assert '\nOK\n' in (D/'TEST717_0.txt').read_text()
 runs=[]
 for b,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if runs:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  prev=raw;runs.append(one(b,axis(raw),y))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 for tag in runs[0]:
  x=pd.DataFrame(runs[0][tag]+runs[1][tag]);print(tag,len(x))
  if tag=='gate':print(x.to_string(index=False))
  x.to_csv(D/(tag+'717.csv'),index=False,mode='x')
 print('PASS')
