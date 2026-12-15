from pre738 import *
frozen('FREEZE738.txt')
def select(tag):
 x=load(D/f'{tag}738.csv')
 return x[~x.block.str.contains('Q')]
x=select('ledger')
u=['CR','BR','IR']
a=x.pivot(index=['block','h'],columns='rule',values='loss')
print(a.to_string(float_format=lambda z:f'{z:.9f}'))
for f in ['loss','mae','rmse']:
 a=x.pivot(index=['block','h'],columns='rule',values=f)
 print(f,a[u].rsub(a.XP,axis=0).to_string(float_format=lambda z:f'{z:.11g}'))
p=select('params')
print(p[p.rule.isin(u)][['block','h','rule','theta','rank','clipped']].to_string(index=False,float_format=lambda x:f'{x:.10f}'))
print(p.groupby('rule').clipped.sum())
print(select('support').to_string(index=False))
for tag in ('dates','decomposition','gains'):
 x=select(tag)
 if tag=='gains':x=x[x.parent=='XP']
 print(x.to_string(index=False))
for (y,h,a),t in select('groups').query('n>0').groupby(['block','h','axis']):
 table=t.pivot(index='key',columns='rule',values='dq')
 for l in u:print(y,h,a,l,(table.XP>table[l]).sum(),table.index[table.XP>table[l]].tolist())
print('PASS')
print(load('coverage738.csv').groupby('branch')[['requests','ready','minimum','maximum']].agg({'requests':'sum','ready':'sum','minimum':'min','maximum':'max'}))
print(load('params738.csv').query('clipped>0'))
print(load('gate738.csv'))
