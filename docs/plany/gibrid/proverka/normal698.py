from audit698 import *
for primary in [False,True]:
 def data(k):
  return load(P/'early_698'/(k+'.csv') if primary else D/(k+'698.csv'))
 m=data('moments')
 coeff=data('coeff')
 worst=0
 cols=[f'h{i}' for i in range(17)]
 groups={}
 for key,t in m.groupby(['branch','block','h','channel']):
  t=t.set_index('ticker').loc[list(NAMES)]
  g=t.g.values;B=t[cols].values
  groups[key]=g,B
  eq(B,B.T);assert np.linalg.eigvalsh(B).min()>=-1.e-10
 for (branch,block,h,code),t in coeff.groupby(['branch','block','h','rule']):
  if code in OLD:continue
  t=t.set_index('ticker').loc[list(NAMES)]
  g,B=groups[branch,block,h,code if code.endswith('C') else code[0]]
  beta=t.b0.values
  theta=t.t0.values[0]
  if code[-1] in 'GD':
   assert abs(theta-(beta.sum()/18 if code.endswith('G') else 0))<1.e-12
   res=abs(np.einsum('ij,j->i',B,beta)+22*(beta-theta)-g).max()/(1+abs(g).max())
  else:
   eq(beta,np.full(17,theta));res=abs((B.sum()+22)*theta-g.sum())/(1+abs(g.sum()))
  worst=max(worst,res)
 assert worst<=1.e-10
 print('primary',primary,'worst',worst)
 a=m[m.channel.isin(list('SVA'))].groupby(['branch','block','channel','h']).g.sum().unstack()
 print(a.to_string())
print('PASS')
