from score643 import *
for tag in ['opened','input','bars']:
 assert (D/(tag+'642.csv')).read_bytes()==(D/(tag+'643.csv')).read_bytes()
 print(tag,'PASS')
old=load(D/'post642.csv').set_index(rows)
new=load(D/'post643.csv').set_index(rows)
assert len(new)==162
pd.testing.assert_frame_equal(old.loc[new.index],new)
print('p PASS',len(new))
a=load(D/'freeze642.csv').set_index(rows)
b=load(D/'freeze643.csv').set_index(rows)
cnt=0
for key,r in b.iterrows():
 if key[-1].endswith('C'):
  assert a.loc[key[:-1]+(key[-1][0]+'R',)].sha256==r.sha256
  cnt+=1
assert cnt==162
print('parent R/C PASS',cnt)
p=load(D/'params643.csv')
print('kkt',p.global_err.max(),p.local_err.max())
assert p.global_err.max()<1.e-9 and p.local_err.max()<1.e-9
assert not p.loc[p.rule.str.endswith('U'),'personal'].any()
print('caps',p.clipped.sum())
