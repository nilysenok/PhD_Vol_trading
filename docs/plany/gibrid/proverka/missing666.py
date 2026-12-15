from core666 import *
r=read(2016)
raw=r[r.date<pd.Timestamp('2015-04-01')]
ds,x=statuses(raw,np.datetime64('2015-04-01'))
d=pd.read_csv(D/'dates666.csv')
t=d[(d.branch=='full')&(d.block=='2015Q1')]
for s,p,sig in zip(t.s,t.d,t.sha):
 st=x[ds.searchsorted(np.datetime64(p))]
 mask,v,a=limits(st)
 assert sha256(st.astype('i1').tobytes()+mask.tobytes()+np.asarray(a).astype('<i8').tobytes()+repr(v).encode()).hexdigest()==sig
 assert a[1] in (0,1)
print('PASS',len(t))
