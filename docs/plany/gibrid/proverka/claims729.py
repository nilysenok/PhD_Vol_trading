from pre729 import *
frozen('FREEZE729.txt')
def select(tag):
 x=load(D/f'{tag}729.csv')
 return x[~x.block.str.contains('Q')]
x=select('ledger')
for f in ['loss','mae','rmse']:
 a=x.pivot(index=['block','h'],columns='rule',values=f)
 if f=='loss':print(a.to_string(float_format=lambda z:f'{z:.6f}'));print(a.CD-a.CW)
 else: print(a[['CA','CD','CW']].sub(a.L1,axis=0))
p=select('params')
print(p[p.h==22].groupby(['block','rule'])[['risk','avg','A','D','W']].mean())
print(select('decomposition').query('signal=="CA" and h==22').to_string(index=False))
dt=select('dates').query('parent=="L1"')
print(dt[(dt.changes>0)|(dt.h==22)].to_string(index=False))
for (y,h,a),t in select('groups').query('h>=5 and n>0').groupby(['block','h','axis']):
 table=t.pivot(index='key',columns='rule',values='dq')
 for l in ['CA','CW']:print(y,h,a,l,(table.XP>table[l]).sum(),table.index[table.L1>table[l]].tolist())
print('PASS')
