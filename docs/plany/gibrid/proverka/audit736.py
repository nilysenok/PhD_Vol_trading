from run736 import *
frozen('FREEZE736.txt')
for tag,keys,flt in [('menus','ticker','gd'),('signals','branch s',''),('slopes','branch block h ticker','actual gapG normG ed width gapE normE personal average wrong'),('summary','branch block h','span G E errP errA errW')]:
 def table(path):
  return pd.read_csv(path,dtype={'block':str},float_precision='round_trip').set_index(keys.split(),verify_integrity=True).sort_index()
 l=table(D/f'{tag}736.csv');r=table(P/'early_736'/f'{tag}.csv')
 assert set(l)==set(r) and l.index.equals(r.index)
 pd.testing.assert_frame_equal(l.drop(columns=flt.split()),r.drop(columns=flt.split()),check_like=True,check_dtype=False,check_exact=True)
 for field in flt.split():
  v=l[field].to_numpy();w=r[field].to_numpy()
  np.testing.assert_equal(np.sign(v),np.sign(w))
  np.testing.assert_allclose(v,w,equal_nan=True,rtol=0.,atol=1.e-9)
  print(tag,field,np.nanmax(np.abs(v-w)))
 print(tag,len(l),'PASS')
print('PASS')
