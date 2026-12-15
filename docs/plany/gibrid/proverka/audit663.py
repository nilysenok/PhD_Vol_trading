from score663 import *
g=load(D/'graph663.csv')
v=load(D/'variation663.csv')
x=g[g.ready==1]
K=lambda a,b,c:abs(2*b-a-c)/2
vl=K(x.alpha,x.Y-x.m1,x.Z-x.m1)
ve=K(x.X,x.Y,x.Z)
print('VL-VE',max(abs(vl-ve)))
np.testing.assert_allclose(vl,ve,atol=5.e-16,rtol=0.)
for tag in ['params','counts','ledger','groups']:
 d=load(D/(tag+'663.csv'))
 a=d[d.rule=='VL'].drop(columns=['rule']).reset_index(drop=True)
 b=d[d.rule=='VE'].drop(columns=['rule']).reset_index(drop=True)
 for col in a:
  if a[col].dtype.kind=='f':
   print(tag,col,max(abs(a[col]-b[col])))
  elif not a[col].equals(b[col]):
   print(tag,col,(a[col]!=b[col]).sum())
print('exacts',v.pivot(index=['branch','block'],columns='rule',values='nonzero')[['VL','VE']])
print('capped',load(D/'params663.csv').query('capped>0')[['branch','block','h','rule','ticker','capped']])
print('PASS')
