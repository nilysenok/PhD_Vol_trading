from score657 import *
def archive(tag):return load(D/(tag+'657.csv'))
def outer(tab):return tab[~tab.block.str.contains('Q')]
L=archive('ledger')
g=outer(L).pivot(index=['block','h'],columns='rule',values='loss')
print('loss',g[["XP","R"]].to_string())
print('delta millionths',((g.sub(g.R,axis=0))*1e6).round(5).to_string())
print('A vs K',1e6*(g.K-g.A))
q=outer(archive('params'))
print(q.T.to_string())
print(outer(archive('decomposition')).to_string(index=False))
z=outer(archive('gains'))
print(z[z.parent=='XP'].to_string(index=False))
a=outer(archive('contribution')).groupby(['block','h'])[['a','b','c','cost','gain']].sum()
assert abs(a['a']+a.b+a.c-a.cost-a.gain).max()<1.e-13
print((a*1.e6).round(6).to_string())
print(archive('decision').to_string(index=False))
for (y,h),t in archive('groups').groupby(['block','h']):
 m=t.pivot(index=['axis','key'],columns='rule',values='dq').fillna(0.)
 d=(m.XP-m.R)*1e6
 for key in ['ticker','month','t']:
  b=d.loc[key];print(y,h,key,(b>0).sum(),b.idxmin(),b.min(),b.idxmax(),b.max(),b.sum(),b.to_dict() if key=='t' else '')
f=archive('params')
print('eligible except cold',len(f[f.N>0]),'gain pos',sum(f.gain>0))
