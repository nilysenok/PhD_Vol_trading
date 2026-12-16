from core813 import np,NAMES,BAD,ranks,geom,bars
def sign(x):return int(x>0)-int(x<0)
def code(a):
 return np.where(abs(a)<=1.e-12,0,np.sign(a)).astype(int)
def temporal(U,V,X,Y):
 active=(U>0)&(V>0)
 m=int(active.sum())
 if not m:return [0]*7
 a=X[active]/U[active];b=Y[active]/V[active]
 keep=np.ones((m+1,m),bool)
 keep[1:]=~np.eye(m,dtype=bool)
 def weight(scale):
  z=keep*scale[active]
  return z/np.maximum(z.sum(1,keepdims=True),1)
 al=weight(U);be=weight(V)
 g=(al*a-be*b).sum(1)
 d=((al+be)*(a-b)).sum(1)/2
 w=((al-be)*(a+b)).sum(1)/2
 assert abs(g-d-w).max()<1.e-11
 flips=code(d[1:])
 bits=1<<np.flatnonzero(active)
 return [m,*code(np.array([g[0],d[0],w[0]])).tolist(),*(int(bits[flips==i].sum()) for i in [-1,0,1])]
def rec(d,z,i):
 out=[int(d[i-1].astype(int)) if i else -1,0]+[0]*34
 if i<20 or BAD in d[i-20:i]:return out
 cube=z[i-20:i].reshape(4,5,51,2)
 ok=(cube[...,0]>=0).all(0)
 out[2:7]=(ok*(1<<np.arange(51))).sum(1).tolist()
 if ok.sum()<120:
  out[1]=1;return out
 assert (ok.sum()-ok.sum(1)).min()>=69
 out[1]=2
 sub=(cube*ok[None,:,:,None]).sum(2)
 totals=sub.sum(1)
 pg,qg=totals.T.tolist()
 items=[]
 for p,q in np.concatenate([totals[None],totals[None]-sub.transpose(1,0,2)]).transpose(0,2,1).tolist():
  items.append(geom(ranks(p),ranks(q)))
 mirror=ok[:,:25]&ok[:,:25:-1]
 delta=(cube[:,:,:25:-1]-cube[:,:,:25])*mirror[None,:,:,None]
 V,U=abs(delta).sum(2).reshape(20,2).T
 Y,X=delta.sum(2).reshape(20,2).T
 return out[:7]+pg+qg+[items[0][4],items[0][6]]+[sign(row[j]) for j in (5,7) for row in items]+temporal(U,V,X,Y)
def matrix(s,book):
 return np.asarray([[rec(d,z,k) for k in d.searchsorted(s)] for d,z in book],dtype='<i8').transpose(1,0,2).copy()
def classify(k,x):
 a=x[:,0];others=x[:,1:]
 opposite=(others*a[:,None]<0).any(1)
 zero=(a!=0)&(others==0).any(1)
 return {k+name:int(val.sum()) for name,val in zip(('plus','minus','stableP','stableM','flip','lost'),(a>0,a<0,(x>0).all(1),(x<0).all(1),opposite,zero))}
def tally(z,old):
 live=z[:,1]==2
 assert live[old[:,1]==2].all()
 assert np.array_equal(old[:,0],z[:,0]) and np.array_equal(old[:,1]==0,z[:,1]==0)
 a=z[live]
 out=dict(days=len(z),cold=(z[:,1]==0).sum(),short=(z[:,1]==1).sum(),live=len(a),old=(old[:,1]==2).sum(),cells=sum(bin(i).count('1') for i in a[:,2:7].flat),Xfree=(a[:,15]>0).sum(),Lfree=(a[:,16]>0).sum())
 out.update(classify('X',a[:,17:23]));out.update(classify('L',a[:,23:29]))
 t=a[a[:,29]>=2]
 out.update(daysT=a[:,29].sum(),validT=len(t))
 sets=np.where(t[:,33:36]>0,[-1,0,1],t[:,31,None])
 out.update(classify('D',np.column_stack([t[:,31],sets])))
 out.update(GD=(t[:,30]*t[:,31]<0).sum(),GW=(t[:,30]*t[:,32]<0).sum())
 return out,[len(a)>=22 and out['Xfree']>=2 and min(out['Xplus'],out['Xminus'])>0,len(a)>=22 and min(out['XstableP'],out['XstableM'])>0,len(t)>=22 and min(out['Dplus'],out['Dminus'])>0]
