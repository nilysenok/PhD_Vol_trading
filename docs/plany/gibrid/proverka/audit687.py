from pre687 import *
def enforce(path):subprocess.run(['shasum','-a','256','-c',path],cwd=D,check=True)
def compare(tag,key):
 def load(p):return pd.read_csv(p,float_precision='round_trip',dtype={'block':str}).set_index(key).sort_index()
 mine=load(D/(tag+'687.csv'));other=load(P/'early_687'/(tag+'.csv'))
 assert mine.index.is_unique and mine.index.equals(other.index) and set(mine.columns)==set(other.columns)
 for c in mine:
  a,b=mine[c],other[c]
  if a.dtype.kind=='f':
   assert a.isna().equals(b.isna())
   err=abs(a-b)
   print(tag,c,len(a),err.max(),a.isna().sum())
   assert (err.dropna()<=1.e-9*(1+abs(a.dropna()))).all()
  else:
   print(tag,c,len(a),a.isna().sum())
   pd.testing.assert_series_equal(a,b,check_dtype=False,check_exact=True)
 print(tag,'PASS',len(mine))
if __name__=='__main__':
 enforce('SYNTH687.txt');enforce('PREFREEZE687.txt')
 compare('support',['branch','block'])
