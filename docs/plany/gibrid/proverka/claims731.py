from pre731 import *
frozen('FREEZE731.txt')
def select(tag):
 x=load(D/f'{tag}731.csv')
 return x[~x.block.str.contains('Q')]
x=select('ledger')
u=['ST','RT','OT']
a=x.pivot(index=['block','h'],columns='rule',values='loss')
print(a.to_string(float_format=lambda z:f'{z:.9f}'))
for f in ['loss','mae','rmse']:
 a=x.pivot(index=['block','h'],columns='rule',values=f)
 print(f,a[u].rsub(a.XP,axis=0))
p=select('params')
for tag in ['params','coverage']:
 z=select(tag)
 if tag=='params':z=z[z.rule.isin(list(CH))].rename(columns={'rule':'signal'})
 for key,part in z.groupby(['block','h','signal']):
  if tag=='params':print(key,'G, theta min max, theta>0, mean and max weight',part.G.mean(),part.theta.min(),part.theta.max(),(part.theta>0).sum(),part.weight.mean(),part.weight.max())
  else:print(key,'current/ready, mean rms, max',part.current.sum(),part.ready.sum(),part.rms.mean(),part.maximum.max())
for tag in ('dates','decomposition','gains'):
 x=select(tag)
 if tag=='gains':x=x[x.parent=='XP']
 print(x.to_string(index=False))
for (y,h,a),t in select('groups').query('n>0').groupby(['block','h','axis']):
 table=t.pivot(index='key',columns='rule',values='dq')
 for l in u:print(y,h,a,l,(table.XP>table[l]).sum(),table.index[table.XP>table[l]].tolist())
print('PASS')
