from score643 import *
import score643
def decompose(meta,dates,y,h,archive,assign,beta,F):
 ok=y>0
 label=np.zeros((*ok.shape,3),int)
 for i,(ds,n,e,st) in enumerate(archive):
  idx=ds.searchsorted(dates[ok[:,i]])
  assert (ds[idx]==dates[ok[:,i]]).all()
  label[ok[:,i],i]=e[idx+h,:3]
 result=[];w=1./(17*ok.sum(0))
 for rule in RULES[5:]:
  t=rule[0];j='FPR'.index(t)
  base=F[:,:,RULES.index(t+'C')]
  b=assign[rule]
  cur=F[:,:,RULES.index(rule)]
  gain=np.where(ok,(y/base-y/cur+np.log(base/cur))*w,0.)
  one=(label[:,:,j]==1)&ok
  a=fsum(gain[one]);other=fsum(gain[~one])
  q=np.where(one,(np.log1p(b)-y/F[:,:,1]/beta[t+'R'][4][:,1]*b)*w,0.)
  conditional=fsum(q.ravel())
  if rule[1]=='R':assert abs(a+other-next(r['gain'] for r in reversed(splits) if r['branch']==meta['branch'] and r['block']==meta['block'] and r['h']==h and r['signal']==t+'R' and r['parent']==t+'C'))<1.e-11
  result.append(dict(**meta,h=h,signal=rule,event=a,rest=other,conditional=conditional,gain=a+other))
 return result

g=load(D/'gains643.csv')
splits=g.to_dict('records')
frozen=load(D/'freeze643.csv').set_index(rows)
output=[]
for meta,dates,block,axes,pack,F in generate():
 for h in H:
  for i,r in enumerate(RULES):assert sha(F[h][:,:,i])==frozen.loc[meta['branch'],meta['block'],h,r].sha256
  y=targets(block,dates,h)
  output.extend(decompose(meta,dates,y,h,pack[1],pack[2][h],pack[3][h],F[h]))
new=pd.DataFrame(output)
old=load(D/'effect643.csv')
pd.testing.assert_frame_equal(new[new.signal.str.endswith('R')].reset_index(drop=True),old,check_exact=True)
write('expanded',output)
print('all effects',len(output),'R matches frozen',len(old))
