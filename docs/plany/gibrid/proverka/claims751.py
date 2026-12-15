from run711 import load,D
def read(n):return load(D/(n+'751.csv'))
d=read('decision')
print('passed',d.passed.sum())
print(d[d.signal.eq('WJ')].to_string(index=False))
assert d.passed.eq((d.branch=='full')&(d.signal=='WJ')&(d.h!=5)).all()
def ext(z):return z[z.block.isin(['2016','2018']) & z.h.eq(22)]
z=read('prices')
assert not z.refused.any()
print(ext(z[z.base.eq('O')]))
e=ext(read('effects'))
for b in ['2016','2018']:
 v=e[e.block==b].set_index('rule')
 idx='OWJC OWJA OWJD OWJM OWTD ODJD RWJD ODJDC'.split()[:-1]+['ODJC']
 q=v.loc[idx]
 print(b,q[['changed','used','dates','win','flips']].join(q[['linear','cost','gain']]*1.e6).to_string())
 l=ext(read('ledger'))
 l=l[l.block==b].set_index('rule')
 print((l.loc['XP',['mae','rmse']]-l.loc['OWJD',['mae','rmse']])*1.e6)
 g=ext(read('groups'))
 g=g[g.block==b].pivot(index=['axis','key'],columns='rule',values='dq')
 u=(g.XP-g.OWJD)*1.e6
 for k in ['ticker','month','t']:
  sub=u.loc[k]
  print(k,len(sub),sum(sub>1.e-6),sub.idxmax(),sub.max(),sub.idxmin(),sub.min(),sum(sub))
  assert abs(sum(sub)-q.loc['OWJD','gain']*1.e6)<1.e-7
