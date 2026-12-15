from pre696 import *
q=pd.read_csv(D/'summary696.csv')
u=pd.read_csv(D/'changes696.csv')
p=pd.read_csv(D/'profiles696.csv')
a=(P/'deep_696/ANALIZ.md').read_bytes()
print(hashlib.sha256(a).hexdigest(),flush=True)
lines=a.decode().split('```')
eq=np.testing.assert_equal
def table(k,n):
 return np.array([list(map(int,l.split()[-n:])) for l in lines[k].splitlines()[2:] if l.strip()])
eq(q[['h','flip_d','flip_l','S','V','A','robust']].values,table(1,7))
m=u.query('h==22').groupby(['branch','year'],sort=False)[['F','W','reaction','mass','level']].agg(lambda x:x.abs().mean())*1e6
print(m.to_string(),flush=True)
eq(m.round().values,table(3,5))
b=u.query("branch=='T2019' and year==2018 and h==22")
print(b[['ticker','flip_d','flip_l','stable_l','robust']].to_string(),flush=True)
assert set(b[(b.flip_d==1)&(b.stable_l==1)].ticker)==set('LKOH LSRG MOEX MTLR NVTK'.split())
assert b[(b.flip_d==1)&(b.flip_l==1)].ticker.tolist()==['HYDR']
assert b[(b.flip_d==0)&(b.flip_l==1)].ticker.tolist()==['OGKB','RTKM']
assert b[b.robust==1].ticker.tolist()==['OGKB']
assert (p[['p0','p1']]>0).all().all() and p.undefined.sum()==q.missing.sum()==0
assert (q.query('h==5 and year==2016').date=='2015-08-24').all()
assert q[['passS','passV','passA']].values.sum()==0
assert '6 passed' in (P/'deep_696/tests_696.txt').read_text()
print('PASS')
