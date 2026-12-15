import hashlib
from run681 import *
print(hashlib.sha256((P/'deep_681/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
q=load('errors');w=q[~q.block.str.contains('Q')].copy()
eq((w[['level','gain']].values.reshape(6,6)*1e6).round(),[[19423,2438,-103,-42,6308,1617],[32567,7193,-177,-98,7307,2143],[-14990,-3814,-1293,-370,-4882,108],[4615,-2042,10,2,-1918,-1179],[-15369,-6824,213,71,-3457,-1306],[-510,537,-87,-10,548,-19]])
z=w[w.h==22]
eq(z[['winners','months']],[[0,2],[0,1],[11,7],[17,3],[3,2],[3,7]])
eq((z[['peak','linear']]*1e6).round(),[[384,-3731],[23,-369],[12,109],[907,564],[38,-10],[8,-19]])
eq((z.cost.values*1e6).reshape(2,3)[:,0].round(),[84,27])
eq((z.cost.values*1e6).reshape(2,3)[:,1:].round(2),[[.34,1.21],[.05,.28]])
eq(z.iloc[3][['tau','F','U']].to_numpy(dtype=float).round(6),[2.435643,2.436180,2.434993])
eq(z.P>z.tau,[False]*3+[True]*3)
g=load('groups')
def sub(y,k,ax):
 return g[(g.h==22)&(g.signal==k)&(g.block==str(y))&(g.axis==ax)].set_index('key').gain
m=sub(2018,'S','month')
t=sub(2018,'S','ticker')
nums=np.array([m['2018-04'],m['2018-12'],t['VTBR'],t['IRAO']])
print(nums)
eq(nums.round(6),[.013890,-.002788,.000923,.000297])
assert sub(2016,'S','ticker').idxmin()=='MTLR'
assert sub(2018,'A','month').idxmin()=='2018-04'
assert '8 passed' in (P/'deep_681/tests_681.txt').read_text() and '133 942' in (P/'deep_680/ANALIZ.md').read_text()
assert 133942+972==134914
print('PASS')
