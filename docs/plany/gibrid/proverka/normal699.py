from audit699 import *
from scipy.linalg import null_space
def verify(primary):
 def data(tag):
  return load(P/'early_699'/(tag+'.csv') if primary else D/(tag+'699.csv'))
 co=data('coeff');a=data('audit').set_index(['branch','block','channel','h'])
 m=verified('moments')
 m=m[m.channel=='S']
 worst=0
 idx=co.set_index(['branch','block','h','rule']).sort_index()
 for (br,blk,h),t in m.groupby(['branch','block','h']):
  t=t.set_index('ticker').loc[list(NAMES)]
  g=t.g.values;B=t[[f'h{i}' for i in range(17)]].values
  one=np.ones(17);H1=B.sum(1)
  b0=g.sum()/(22+B.sum())
  bL=g.sum()/(22*17/18+B.sum())
  cost=lambda x:x.dot(mul(B,x))/2-g.dot(x)+11*(x.mean()**2+((x-x.mean())**2).sum())
  prev=-np.inf
  def coeff(rule):
   return idx.loc[br,blk,h,rule].set_index('ticker').loc[list(NAMES)]
  for ch in 'SVA':
   f=coeff(ch+'R');z=f.b0.values
   details=a.loc[br,blk,ch,h]
   eq(z.mean(),details.b);eq(cost(z),details.Q)
   assert prev<=cost(z)+1.e-9;prev=cost(z)
   d=z-z.mean()
   eq(z.mean()*one,f.t0.values)
   eq(bL*one,coeff(ch+'L').b0.values)
   eq(np.roll(z,1),coeff(ch+'C').b0.values)
   eq(f.bx.values,coeff(ch+'C').bx.values)
   grad=mul(B,z)-g+22*(d+one*z.mean()/17)
   X=[]
   if ch!='S':
    eq(z.mean(),b0)
    X.append(one)
   if ch=='A' and np.linalg.norm(H1-H1.mean())>1e-12:
    eq(d.dot(H1),0)
    X.append(H1)
   if X:
    T=null_space(np.array(X))
    grad=mul(T,mul(T.T,grad))
   worst=max(worst,abs(grad).max()/(1+abs(g).max()))
  assert prev<=cost(b0*one)+1.e-9
 assert worst<=1.e-10
 print('primary',primary,'worst',worst)
if __name__=='__main__':
 verify(False);verify(True)
 print('PASS')
