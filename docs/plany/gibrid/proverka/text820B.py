from pre820 import *
def read(name):
 t=load(D/(name+'820.csv'))
 return t[~t.block.str.contains('Q')]
p=read('personal');g=read('groups');s=read('scores')
x=s[(s.scope=='all')&(s.rule=='L_J')]
print(x.pivot(index='channel',columns=['block','h'],values='score').to_string(float_format=lambda n:f'{n:.5f}'))
cols=['base','future','anchor','residual']
for (year,channel),t in p[p.h==22].groupby(['block','channel']):
 a=p[(p.h==1)&(p.block==year)&(p.channel==channel)]
 assert (t.n==t.m).all() and (a.m.values==t.m.values).all()
 u=t[cols].mean()
 v=t.set_index('ticker')[cols].sum(1)/17
 b=s[(s.channel==channel)&(s.block==year)&(s.h==22)&(s.scope=='all')]
 z=g[(g.block==year)&(g.h==22)&(g.channel==channel)]
 print(year,channel,t.m.sum(),t.train.sum(),t['clip'].sum(),t.distance.mean())
 print('  sums',[f'{e:.6f}' for e in u.cumsum()],sum(a.sign.values*t.sign.values<0))
 print('  parts',list(u))
 print('  extremes',v.idxmin(),v.min(),v.idxmax(),v.max(),v.SBER,v.PHOR,v.MTLR)
 print('  names,posmonths,t',sum(v>1.e-12),sum(z[z.axis=='month'].score>0),list(z[z.axis=='t'].score))
 print('  scores',dict(zip(b.rule,b.score)),b[b.rule=='L_J'].peak.iat[0])
 q=s[(s.channel==channel)&(s.block==year)&(s.scope=='matched')&(s.rule=='L_J')]
 assert abs(q[q.h==1].score.iat[0]-u['base'])<1e-12
 assert abs(q[q.h==22].score.iat[0]-u.sum())<1e-12
