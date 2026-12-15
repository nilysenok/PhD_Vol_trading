from core718 import *
from run716 import D,repo,P,read,INPUT,axis,load,seal,subprocess
card='docs/plany/gibrid/kartochki/K721_krug718.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','20e2074ef:'+card],cwd=D)
def decisions(table):
 out=[]
 for (br,b,h,ch),g in table[table.kind=='year'].groupby(['branch','block','h','channel']):
  assert len(g)==17
  item=dict(branch=br,block=b,h=h,channel=ch)
  for tag in ('d','e'):
   vals=[]
   for r in g.to_dict('records'):
    def one(j):
     f=[int(r[f'x{j}c{c}']) for c in (1,2,3)]
     return Fraction(sum(f) if tag=='e' else f[1]-f[0],16*int(r[f'x{j}']))
    if r['x0']*r['x1']:
     t=one(1)-one(0);assert float(t)==r[tag];vals.append(t)
   avg=sum(vals)/17 if len(vals)==17 else np.nan
   pos=sum(z>0 for z in vals);neg=sum(z<0 for z in vals)
   item.update({tag:float(avg),tag+'positive':pos,tag+'negative':neg,tag+'passes':int(avg>0 and pos>=9)-int(avg<0 and neg>=9)})
  out.append(item)
 return pd.DataFrame(out)
if __name__=='__main__':
 seal('SYNTH718.txt');seal('FREEZE716.txt')
 assert '\nOK\n' in (D/'TEST718_0.txt').read_text()
 assert (D/'GUARD718.txt').read_text().endswith('PASS 18/18' + chr(10))
 runs=[]
 for b,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if runs:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  prev=raw;runs.append(run(axis(raw),y,b))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 for tag in runs[0]:
  x=pd.DataFrame(runs[0][tag]+runs[1][tag]);print(tag,len(x))
  if tag=='gate':print(x.to_string(index=False))
  if tag=='rows':
   dec=decisions(x);print(dec[dec.block.isin(['2016','2018'])].to_string(index=False))
   dec.to_csv(D/'decisions718.csv',index=False,mode='x')
  x.to_csv(D/(tag+'718.csv'),index=False,mode='x')
 print('PASS')
