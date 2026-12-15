from pre730 import *
frozen('FREEZE730.txt')
def select(tag):
 x=load(D/f'{tag}730.csv')
 return x[~x.block.str.contains('Q')]
x=select('ledger')
u=['AR','TR','MR']
a=x.pivot(index=['block','h'],columns='rule',values='loss')
print(a[['XP']+u+['U','AC','TL']].to_string(float_format=lambda z:f'{z:.6f}'))
for f in ['loss','mae','rmse']:
 a=x.pivot(index=['block','h'],columns='rule',values=f)
 print(f,a[u].rsub(a.XP,axis=0))
p=select('params')
print(p[p.rule.isin(u)][['block','h','rule','theta','rank','clipped']].to_string(index=False,float_format=lambda x:f'{x:.10f}'))
print(p.groupby('rule').clipped.sum())
print(select('support').to_string(index=False))
print(select('decomposition').query('signal=="AR"').to_string(index=False))
dt=select('dates')
print(dt[(dt.rule=='AR')|(dt.h==22)].to_string(index=False))
for (y,h,a),t in select('groups').query('h>=5 and n>0').groupby(['block','h','axis']):
 table=t.pivot(index='key',columns='rule',values='dq')
 for l in (['AR'] if h==5 else ['MR']):print(y,h,a,l,(table.XP>table[l]).sum(),table.index[table.XP>table[l]].tolist())
print(.1*(.1-np.log1p(.1)))
p=load(P/'early_730/decomposition_main.csv')
v=load(P/'early_730/gains.csv').query("parent=='XP'")
z=p.merge(v,on=['branch','block','h','signal'],validate='one_to_one')
assert len(z)==162 and abs(z.gain_x-z.gain_y).max()<1.e-11
print('PASS')
