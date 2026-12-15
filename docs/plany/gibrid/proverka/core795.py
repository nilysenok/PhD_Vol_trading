from core592 import np,NAMES,BAD
w=np.arange(-21,22,2,dtype=np.int64)
W=(w*w).sum()
def calendar(df):
 a=df.pivot(index='date',columns='ticker',values='rv').reindex(columns=list(NAMES))
 ds=a.index.to_numpy(dtype='datetime64[D]');u=a.to_numpy(dtype=float,copy=True)
 u[ds==BAD,NAMES.index('IRAO')]=np.nan
 return ds,np.where(np.isfinite(u),np.rint(u*10**12),-1).astype('<i8')
def minus(a):return a.sum(1,keepdims=True)-a
def moments(b):
 q=b.sum(2)
 u=22*b-q[:,:,None]
 r=(u*w).sum(2)
 c=(minus(u)**2).sum(2)-minus((u*u).sum(2))
 t=minus(r)
 d=t*t-minus(r*r)
 return r,(c,t,d,W*c-d)
def metrics(b,live):
 q=b.sum(2);m=minus(live.astype('i8'))
 r,z=moments(b)
 shifted=np.stack([np.roll(row,k+1,axis=-1) for k,row in enumerate(b.transpose(1,0,2))],axis=1)
 np.testing.assert_equal(shifted.sum(2),q)
 _,other=moments(shifted)
 a=minus(q);v=minus(q*q)
 assert np.all(m*v>=a*a)
 data=np.stack([live,q,r,m,a,v,*z,*other],axis=-1).astype('<i8')
 data[:,:,4:][m<9]=0
 return data
def make(ds,u,s):
 ix=ds.searchsorted(s);ok=ix>=23
 data=np.zeros((len(s),17,14),'<i8')
 if not ok.any():return data
 days=u[ix[ok,None]-np.arange(1,24)].transpose(0,2,1)
 live=(days>=0).all(2)
 b=np.sign(days[:,:,:1]-days[:,:,1:])*live[:,:,None]
 data[ok]=metrics(b,live)
 return data
def personal(v):
 ok=v[:,0]>0;don=v[:,3]>=9;both=don&ok
 x=v[both];m=x[:,3];a=x[:,4];b=x[:,5]
 changes=(x[:,6:10]!=x[:,10:14]).sum(axis=0)
 row=dict(own=ok.sum(),donors=don.sum(),both=both.sum(),minimum=v[:,3].min(),levels=len(set(zip(a,b))),spread=(m*b>a*a).sum(),**dict(zip('CTDH',changes)),opposite=(np.sign(x[:,8])*np.sign(x[:,9])<0).sum(),counts=len(set(m)))
 A=row['both']>=22 and row['levels']>=2 and row['spread']>0
 C=A and row['C']>0
 T=C and all(row[k]>0 for k in 'TDH')
 return row,np.array([A,C,T],int)
