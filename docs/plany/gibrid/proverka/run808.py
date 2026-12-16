from run789 import inputs,D,P,repo,pd,subprocess,hashlib,seal,load,INPUT
from core808 import *
import core807 as old
card='docs/plany/gibrid/kartochki/K811_krug808.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','b60d39c41:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}808.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def history():
 seal('SYNTH808.txt');seal('FREEZE807.txt')
 check=load(D/'blocks807.csv').set_index(['branch','block'])
 count=0
 assert (D/'TEST808_2.txt').read_text().endswith('OK\n')
 prev=None;INPUT.clear()
 ref=load(D/'source636.csv')
 for br,y in [('full',2016),('T2019',2018)]:
  raw,rec=inputs(y)
  pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref.iloc[:len(INPUT)],check_exact=True)
  bank=[(d,grid(d,t,p)) for d,t,p,_,_ in rec]
  prior=[(d,old.grid(d,t,p)) for d,t,p,_,_ in rec]
  if prev:
   for (d,a),(t,b) in zip(bank,prev):
    np.testing.assert_equal(d[:len(t)],t);np.testing.assert_equal(a[:len(t)],b)
  prev=bank
  days=np.unique(raw.date.to_numpy(dtype='datetime64[D]'))
  for period in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   s=days[(days>=np.datetime64(period.start_time,'D'))&(days<=np.datetime64(period.end_time,'D'))]
   z=panel(s,bank)
   orig=old.panel(s,prior)
   assert check.at[(br,str(period)),'sha256']==hashlib.sha256(orig.tobytes()).hexdigest()
   count+=1
   live=orig[:,:,1]==3
   assert (z[:,:,1][live]==3).all()
   np.testing.assert_equal(z[:,:,0],orig[:,:,0])
   np.testing.assert_equal(z[:,:,5:][live],orig[:,:,4:][live])
   for k in [0,-1]:
    def past(d,t,p,rv,name):
     i=d.searchsorted(s[k]);j=t.searchsorted(s[k])
     return d[:i],grid(d[:i],t[:j],p[:j])
    np.testing.assert_equal(z[k],panel(s[[k]],[past(*r) for r in rec])[0])
   yield dict(branch=br,block=str(period)),s,z
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),ref,check_exact=True)
 assert count==18;print('PASS K810',count)
def run():
 detail=[];blocks=[];gate=[]
 for meta,s,z in history():
  flags=np.zeros(3,int);vals=metrics(z)
  for i,nm in enumerate(NAMES):
   row,f=count(z[:,i],vals[:,i]);flags+=f
   detail.append(dict(**meta,ticker=nm,**row))
  blocks.append(dict(**meta,days=len(s),sha256=hashlib.sha256(z.tobytes()).hexdigest(),**dict(zip('ARS',flags))))
 for br,g in pd.DataFrame(blocks).groupby('branch'):
  for k in 'ARS':
   a=g[k].to_numpy()==17
   gate.append(dict(branch=br,channel=k,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 for tag,rec in [('detail',detail),('blocks',blocks),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
