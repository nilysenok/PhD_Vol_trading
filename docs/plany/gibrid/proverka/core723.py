from core592 import NAMES,H,axis,base,np,BAD,fsum
def check(x,y):
 assert np.isfinite(x).all() and np.isfinite(y).all()
 np.testing.assert_allclose(x,y,atol=1.e-11,rtol=0.)
def previous(ax,days):
 return np.column_stack([[base(y[:ix])[1] for ix in d.searchsorted(days)] for d,y in ax])
def targets(ax,days,h):
 y=np.full((len(days),17),np.nan)
 v=np.full(y.shape,np.datetime64('NaT','D'))
 for i,(ds,r) in enumerate(ax):
  ok=(ds>=days[0])&(ds<=days[-1]);d=ds[ok]
  j=days.searchsorted(d[:-h]);np.testing.assert_equal(days[j],d[:-h])
  y[j,i]=r[ok][h:];v[j,i]=d[h:]
 return y,v
def threshold(f,g):
 assert (f>0).all() and (g>0).all() and np.isfinite(f).all() and np.isfinite(g).all()
 d=(g-f)/f
 z=f*np.divide((1.+d)*np.log1p(d),d,where=d!=0,out=np.ones_like(d))
 a=.5*(f+g)
 assert np.all(z<=a+1.e-14*a)
 return a,z
def decompose(f,g,y):
 assert (y>0).all() and np.isfinite(y).all() and len(y)>0
 a,z=threshold(f,g);d=(g-f)/f
 k=(g-f)*(y-a)/(f*g)
 j=(g-f)*(a-z)/(f*g)
 q=(g-f)*y/(f*g)-np.log1p(d)
 check(k+j,q)
 ef=f-y;eg=g-y
 rf=np.sqrt((ef*ef).mean());rg=np.sqrt((eg*eg).mean())
 rm=2*(g-f)*(y-a)/(rf+rg) if rf+rg>0 else np.zeros_like(y)
 check(rm.mean(),rf-rg)
 check(q,(y/f-1-np.log(y/f))-(y/g-1-np.log(y/g)))
 def profile(p):
  r=y/p;m=fsum(r)/len(r)
  return m,m-1-np.log(m),np.log(m)-np.log(r).mean()
 mf,df,sf=profile(f);mg,dg,sg=profile(g)
 level=df-dg;shape=sf-sg
 check(level+shape,q.mean())
 matrix=np.stack([q,k,j,abs(ef)-abs(eg),rm],axis=1)
 assert np.isfinite(matrix).all()
 return matrix,(f!=g)&(y>z)&(y<a),f<=np.median(f),dict(mf=mf,mg=mg,df=df,dg=dg,level=level,shape=shape)
cols=['q','k','j','mae','rmse']
def parts(hdr,f,g,y,days,t,v,outer):
 assert np.isfinite(f).all() and np.isfinite(g).all() and min(f.min(),g.min())>0
 weights=[];profiles=[];labels={k:[] for k in ['ticker','band','low','month','t','date']}
 for i,name in enumerate(NAMES):
  ix=y[:,i]>0
  assert ix.any()
  mat,band,low,p=decompose(f[ix,i],g[ix,i],y[ix,i])
  n=len(mat)
  weights.append(mat/(17*n))
  profiles.append(dict(**hdr,ticker=name,n=n,**p))
  for k,sub in [('ticker',np.repeat(name,n)),('low',low.astype(int)),('band',band.astype(int)),('month',days[ix].astype('datetime64[M]')),('t',t[ix,i]),('date',v[ix,i])]:labels[k].append(sub.astype(str))
 weights=np.concatenate(weights);n=len(weights)
 total=np.array([fsum(z) for z in weights.T])
 rows=[dict(**hdr,axis='all',key='all',n=n,**dict(zip(cols,total)))]
 for tag,group in labels.items():
  if not outer and tag in ['month','t','date']:continue
  key=np.concatenate(group)
  values=np.array(['0','1']) if tag in ['band','low'] else np.unique(key)
  ids=values.searchsorted(key)
  np.testing.assert_equal(values[ids],key)
  sums=np.array([np.bincount(ids,weights=x,minlength=len(values)) for x in weights.T]).T
  counts=np.bincount(ids,minlength=len(values))
  check(sums.sum(0),total)
  for label,a,m in zip(values,sums,counts):rows.append(dict(**hdr,axis=tag,key=label,n=m,**dict(zip(cols,a))))
 check(sum(p['level']+p['shape'] for p in profiles)/17,total[0])
 return rows,profiles
