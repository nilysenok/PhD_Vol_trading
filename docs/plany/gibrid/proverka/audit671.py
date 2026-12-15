from run671 import *
def use(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip',dtype={'block':str})
def peaks():
 keys=use('keys671').set_index(['branch','block','h']);out=[]
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y);obs=observations(raw,np.datetime64(str(y+1)+'-01-01'))
  for period in blocks(y)[1:]:
   days=obs.d[(obs.d>=period.start_time.to_datetime64())&(obs.d<=period.end_time.to_datetime64())]
   p=estimate_all(obs,days[0])
   X=issue(obs,days,p)
   for h,m in X.items():
    assert sha(m)==keys.loc[(br,str(period),h),'sha256']
    for k,t in enumerate('SVA'):
     z=m[:,:,6*k:6*k+6];q=np.max(np.abs(z),axis=(0,1))
     out.append(dict(branch=br,block=str(period),h=h,signal=t,peakR=q[0],peakU=q[4],peakC=q[5]))
   if str(period)=='2015Q1':
    x,y0,a,j=sample(obs,days[0],3)
    l=p[3].l;v=(x-l)*(y0-l)/((x+l)**2);w=((x-l)/(x+l))**2
    print(br,'IRAO unbounded', (1+fsum(v))/(2+fsum(w)), [(22+fsum(v[j==k]))/(22+fsum(w[j==k])) for k in (0,1)])
 return pd.DataFrame(out)
def compare(tag,z,key):
 ref=pd.read_csv(P/'early_671'/(tag+'.csv'),float_precision='round_trip',dtype={'block':str}).set_index(key).sort_index()
 own=z.set_index(key).sort_index()
 assert ref.index.is_unique and own.index.equals(ref.index) and set(own.columns)==set(ref.columns)
 fail=[]
 for c in ref:
  x=own[c].to_numpy(dtype=float);y=ref[c].to_numpy(dtype=float)
  ok=np.isclose(x,y,atol=1.e-11,rtol=1.e-10) if ref[c].dtype.kind=='f' else x==y
  print(tag,c,len(x),max(abs(x-y)),sum(~ok))
  if not ok.all():
   k=np.where(~ok)[0][0];print(ref.index[k],x[k],y[k]);fail.append(c)
 return fail
if __name__=='__main__':
 subprocess.run(['shasum','-a','256','-c','PREFREEZE671.txt'],cwd=D,check=True)
 out=peaks()
 out.to_csv(D/'peaks671.csv',mode='x',index=False)
 law=use('maps671').rename(columns={'l':'ell','l0':'ell0','l1':'ell1','r0':'rho0','r1':'rho1','boundary':'bound'})
 u=use('support671').rename(columns={'current':'personal',**{'diff'+r:'different'+r for r in 'LEGUC'}})
 src=use('support618')
 src=src.assign(training=src.dates,available=src.active,eligible=src.second,transitions=src.pairs)
 key=['branch','block','h']
 u=u.merge(src[key+['training','ready','transitions','available','minimum','eligible']],on=key).merge(out,on=key+['signal'])
 errs=compare('law',law,['branch','block','ticker'])+compare('support',u,key+['signal'])
 assert not errs,errs
 print('PASS')
