from score627 import *
data=load(D/'ledger627.csv')
param=load(D/'params627.csv')
print('counts',data.n.sum(),(data.days*17).sum())
print(param[(param.norm==0)&(param.N>0)].to_string(index=False))
p=param[param.N>0].copy()
p['maximum']=p[['l0','l1','l2']].max(1)
p['bound']=p.norm/(2*p.N)
p['norm_theta']=np.hypot(p.t0,p.t1)
assert p.norm_theta.max()<=.5 and p.res.abs().max()<1.e-9
print('theta max and KKT',p.norm_theta.max(),p.res.abs().max())
for t in ('R','C','M'):
 g=p[p.rule.str[-1]==t]
 if t!='M':
  assert g.maximum.max()<=1.e-9
  assert (g.maximum+11*g.norm_theta**2<=1.e-9).all()
  assert (-g.maximum/g.N-g.bound<=1.e-9).all()
 print('in sample',t,len(g),int((g.maximum<0).sum()),int((g.maximum< -1.e-10).sum()),int((g.maximum>0).sum()))
support=[]
for (br,blk,h),frame in data.groupby(['branch','block','h']):
 a=frame.set_index('rule').loss
 for t in 'VJD':
  x=a.XP-a[t+'R'];y=a['T']-a[t+'T'];z=a.OR-a[t+'O']
  common=min(x,y,z)
  more=min(min(a[:5])-a[t+'R'],y,z,a[t+'C']-a[t+'R'],a[t+'M']-a[t+'R'])
  support.append(dict(branch=br,block=blk,h=h,t=t,q='Q' in blk,x=x,y=y,z=z,common=common,win=common>1.e-10,raw=common>0,full=more>1.e-10))
out=pd.DataFrame(support)
out.to_csv(D/'joint627.csv',index=False,mode='x')
for q in (True,False):
 work=out[out.q==q]
 print(q,len(work),work[['win','raw','full']].sum())
 print(work.groupby(['branch','h','t'])[['win','raw','full']].sum())
 print(work.groupby('t')[['win','raw','full']].sum())
print(out[~out.q].to_string(index=False))
print('PASS')
