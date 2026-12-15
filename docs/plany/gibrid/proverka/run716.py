from core716 import *
from run711 import D,repo,P,read,INPUT,axis,load,seal,subprocess
card='docs/plany/gibrid/kartochki/K719_krug716.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','d266040ed:'+card],cwd=D)
def decisions(table):
 x=table[table.kind=='year']
 out=[]
 for (br,b,h,ch),g in x.groupby(['branch','block','h','channel']):
  assert len(g)==17
  item=dict(branch=br,block=b,h=h,channel=ch)
  for tag in ('d','e'):
   for side in ('lo','hi'):
    vals=[]
    for _,r in g.iterrows():
     a=r[tag+side]
     if pd.isna(a):continue
     n=[sum(int(r[f'x{i}j{j}']) for j in range(1,16)) for i in range(2)]
     den=n[0]*n[1];t=round(a*den)
     assert abs(a-t/den)<1.e-15
     vals.append(Fraction(t,den))
    item[tag+side]=float(sum(vals)/17) if len(vals)==17 else np.nan
   m,p=item[tag+'lo'],item[tag+'hi']
   pos=int((g[tag+'sign']==1).sum());neg=int((g[tag+'sign']==-1).sum())
   item.update({tag+'positive':pos,tag+'negative':neg,tag+'passes':int(m>0 and pos>=9)-int(p<0 and neg>=9)})
  out.append(item)
 return pd.DataFrame(out)
if __name__=='__main__':
 seal('SYNTH716.txt');seal('FREEZE711.txt')
 assert '\nOK\n' in (D/'TEST716_0.txt').read_text()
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
   dec.to_csv(D/'decisions716.csv',index=False,mode='x')
  x.to_csv(D/(tag+'716.csv'),index=False,mode='x')
 print('PASS')
