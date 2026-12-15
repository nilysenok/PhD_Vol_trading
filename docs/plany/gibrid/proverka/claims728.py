from pre728 import *
frozen('FREEZE728.txt')
def select(tag):
 x=load(D/f'{tag}728.csv')
 return x[~x.block.str.contains('Q')]
ledger=select('ledger')
g=select('gains')
params=select('params')
for val in ('loss','mae','rmse'):
 print(ledger.pivot(index=['block','h'],columns='rule',values=val).to_string(float_format=lambda x:f'{x:.9f}'))
print(params.groupby(['block','h'])[['n','above']].sum())
print(params.groupby(['block','h'])[['maxprob','Lmax','Mmax','Pmax']].max())
print(params.groupby(['block','h'])[['C','V','res','prob','Lmean','Mmean','Pmean','diffM','diffP']].mean())
print(g[g.parent=='XP'].to_string())
print(select('decomposition').to_string())
print(select('dates').to_string())
for (b,h,a),x in select('groups').query('n>0').groupby(['block','h','axis']):
 table=x.pivot(index='key',columns='rule',values='dq')
 for ch in ['L1','M1','P1']:
  gain=table.XP-table[ch]
  print(b,h,a,ch,(gain>0).sum(),len(gain),gain.idxmin(),gain.min(),gain.idxmax(),gain.max())
print('PASS')
