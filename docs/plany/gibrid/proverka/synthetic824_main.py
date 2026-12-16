"""Synthetic checks for the independently implemented main profile step."""
import numpy as np
from models_v2.gl3v.gibrid import queue824 as r
rng=np.random.default_rng(824)
i=np.tile(np.arange(17),31);v=np.repeat(np.arange(31),17)
x=rng.uniform(-1,1,(len(i),3));rat=np.exp(rng.normal(size=len(i)));live=np.ones(17,bool)
a=r.fit(x,i,rat,v,live)
b=r.fit(x,i,rat*np.repeat(np.exp(rng.normal(size=31)),17),v,live)
for left,right in zip(a,b):np.testing.assert_allclose(left,right,atol=1.e-10,rtol=1.e-11)
assert a[4]<=a[5]<=0
assert not r.fit(x,i,np.ones(len(i)),v,live)[1].any()
assert not r.fit(x,i,rat,v,np.zeros(17,bool))[1].any()
f=rng.uniform(.1,2,(7,17));z=rng.uniform(-1,1,(7,17,3));ok=np.ones((7,17),bool);ok[0,9:]=False
q=r.issue(f,z,ok,[a[1],b[1]])
np.testing.assert_allclose(q['S'].sum(1),f.sum(1),atol=1.e-13,rtol=1.e-13)
for key in q:np.testing.assert_equal(q[key][0],f[0])
for j in (0,-1):
    s=r.issue(f[[j]],z[[j]],ok[[j]],[a[1],b[1]])
    for key in q:np.testing.assert_equal(s[key],q[key][[j]])
print('PASS main synthetic: scale invariance, bound, equal ratios, cold, partial group, sums, prefix')
