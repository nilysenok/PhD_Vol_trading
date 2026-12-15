from score677 import *
def ext(tag):
 t=load(D/(tag+'677.csv'))
 return t[~t.block.str.contains('Q')]
x=ext('ledger');z=x.pivot(index=['block','h'],columns='rule',values='loss')
u=z[['SR','VR','AR']].rsub(z.XP,axis=0)*1e6
for k in 'UC':
 for s in 'SVA':u[s+k]=1e6*(z[s+k]-z[s+'R'])
print(u.to_string(float_format='%.7f'))
print(z.loc[(slice(None),22),:].to_string(float_format='%.9f'))
p=ext('params')
q=p[p.rule.isin(['SR','VR','AR'])&(p.h==22)].groupby(['block','rule']).agg(dict(theta='mean',ready='sum',capped='sum',changed='sum'))
print(q.to_string(float_format='%.10f'))
l=x[(x.h==22)&x.rule.isin(['XP','SR','VR','AR'])]
print((l[['rmse','mae']]*1.e4).to_string(float_format='%.10f'))
e=ext('decomposition').query('h==22')
r=1.e6*e[['level','sorting','cost','within_date','between_date']]
print(r.to_string())
g=ext('gains').query("h==22 and parent=='XP'")
print(g[['block','signal','up','false_up']])
print((g[['cost','best_s','best_v']]*1e6))
assert '11 passed' in (P/'deep_677/tests_677.txt').read_text()
assert '128 974' in (P/'deep_676/ANALIZ.md').read_text() and 128974+1242==130216
print('PASS')
