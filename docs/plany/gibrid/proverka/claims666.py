from core666 import *
print(sha256((P/'deep_666/ANALIZ.md').read_bytes()).hexdigest())
q=pd.read_csv(D/'coverage666.csv')
t=q[(q.block=='2015Q1')&(q.branch=='full')&(q.scope=='Q')]
s=t[(t.h==22)&~t.ticker.isin(['IRAO','ALL'])]
print(s.S.min(),s.S.max())
assert len(s)==16 and s.S.min()==31 and s.S.max()==35
g=t[t.ticker=='ALL']
assert (g.S-g.C==482).all() and (g.V-g.S==62).all()
b=pd.read_csv(D/'bounds666.csv')
assert not b.tighter.any() and not b[b.block!='2015Q1'].missing.any()
s=pd.read_csv(D/'synthetic666.csv',float_precision='round_trip')
np.testing.assert_array_equal(s[['brier_v','brier_w']].round(6),[[.064027,.065155],[.038819,.039365],[.033046,.032853]])
np.testing.assert_array_equal(s.loc[2,['v','truth','max_gap']].to_numpy(dtype=float).round(6),[.472923,.529412,.399218])
for M in range(18):
 for K in range(18-M):
  _,_,(_,_,a,b,c,d)=limits(np.array([-1]*M+[1]*K+[0]*(17-K-M)))
  assert a==c==(17-K-M)*int(K>=8) and bool(b>d)==(K<8<K+M)
print('PASS')
