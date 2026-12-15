from core714 import *
from run711 import D,repo,P,read,INPUT,axis,load,seal,subprocess
card='docs/plany/gibrid/kartochki/K717_krug714.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b1dce02c8:'+card],cwd=D)
def decisions(table):
 x=table[(table.kind=='year')&(((table.branch=='full')&(table.block=='2016'))|((table.branch=='T2019')&(table.block=='2018')))]
 out=[]
 for (br,h,ch),g in x.groupby(['branch','h','channel']):
  assert len(g)==17 and g.n.min()>0
  item=dict(branch=br,h=h,channel=ch)
  for tag in ('cross','gap'):
   vals=[]
   for r in g.itertuples():
    a=getattr(r,tag)
    integer=round(2*r.n*r.n*a)
    assert abs(a-integer/(2*r.n*r.n))<1.e-15
    vals.append(Fraction(integer,2*r.n*r.n))
   mean=sum(vals)/17;positive=sum(v>0 for v in vals)
   item.update({tag:float(mean),tag+'_names':positive,tag+'_passes':int(mean>0 and positive>=9)})
  out.append(item)
 return pd.DataFrame(out)
if __name__=='__main__':
 seal('SYNTH714.txt');seal('FREEZE711.txt')
 assert '\nOK\n' in (D/'TEST714_0.txt').read_text()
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
   dec=decisions(x);print(dec.to_string(index=False))
   dec.to_csv(D/'decisions714.csv',index=False,mode='x')
  x.to_csv(D/(tag+'714.csv'),index=False,mode='x')
 print('PASS')
