from run677 import *
def use(name):return pd.read_csv(D/(name+'.csv'),float_precision='round_trip',dtype={'block':str})
def compare(tag,z,key):
 ref=pd.read_csv(P/'early_677'/(tag+'.csv'),float_precision='round_trip',dtype={'block':str}).set_index(key).sort_index()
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
 subprocess.run(['shasum','-a','256','-c','PREFREEZE677.txt'],cwd=D,check=True)
 law=use('maps677').rename(columns={'minimum':'minN','maximum':'maxN','cauchy':'excess'})
 u=use('support677').rename(columns={'current':'personal',**{'diff'+r:'different'+r for r in 'LEGUC'}})
 src=use('support618')
 src=src.assign(training=src.dates,available=src.active,eligible=src.second,transitions=src.pairs)
 key=['branch','block','h']
 u=u.merge(src[key+['training','ready','transitions','available','minimum','eligible']],on=key)
 errs=compare('law',law,['branch','block','ticker'])+compare('support',u,key+['signal'])
 assert not errs,errs
 print('PASS')
