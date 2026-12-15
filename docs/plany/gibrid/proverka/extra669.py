from score669 import *
g=load(D/'graph669.csv')
assert (g.loc[g.donors<0,EXTRA]==-1).all().all()
print('first sets',set(x.split(' ',3)[-1] for x in (D/'RUN669_0.txt').read_text().splitlines() if x.startswith('FIRST')))
assert len([x for x in (D/'RUN669_0.txt').read_text().splitlines() if x.startswith('FIRST')])==34
for k,f in [('all',g),('2016',g[g.block=='2016']),('2018',g[g.block=='2018'])]:
 a=f[f.donors>=0]
 print(k,len(f),len(a),len(a[a.donors<16]),len(a[a.donors<8]),len(a[a.prev==0]),a.donors.min(),f.ready.sum())
 print(a[['m','m0','eS','eV','eA']].describe())
old=load(D/'freeze668.csv').query("rule=='VR'").set_index(['branch','block','h'])
for rule in ['SL','VL','AL']:
 q=load(D/'freeze669.csv').query('rule==@rule').set_index(['branch','block','h'])
 assert len(q)==54
 pd.testing.assert_frame_equal(q[['days','sha256']],old[['days','sha256']])
print('PASS')
