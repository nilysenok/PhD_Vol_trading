from run798 import *
from core799 import local,query,oldsign,H,stats
card='docs/plany/gibrid/kartochki/K802_krug799.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','c849e8e4a:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}799.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def archive():
 seal('SYNTH799.txt');seal('FREEZE798.txt')
 assert (D/'TEST799_0.txt').read_text().endswith('OK\n')
 ref=load(D/'blocks798.csv').set_index(['branch','block'])
 prev=None;INPUT.clear();stored=[]
 src=load(D/'source636.csv')
 for br,y in [('full',2016),('T2019',2018)]:
  raw,rec=inputs(y)
  pd.testing.assert_frame_equal(pd.DataFrame(INPUT),src.iloc[:len(INPUT)],check_exact=True)
  bank=[(d,close(d,t,p)) for d,t,p,_,_ in rec]
  new=[(d,local(d,t,p)) for d,t,p,_,_ in rec]
  if prev:
   for (d,a),(t,b) in zip(new,prev):
    np.testing.assert_equal(d[:len(t)],t);np.testing.assert_equal(a[:len(t)],b)
  prev=new
  days=np.unique(raw.date.to_numpy(dtype='datetime64[D]'))
  for period in [*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(y,freq='Y')]:
   s=days[(days>=np.datetime64(period.start_time,'D'))&(days<=np.datetime64(period.end_time,'D'))]
   orig=panel(s,bank)
   key=(br,str(period))
   assert hashlib.sha256(orig.tobytes()).hexdigest()==ref.at[key,'sha256']
   z=np.stack([query(s,d,x) for d,x in new],axis=1)
   for k in [0,-1]:
    def past(d,t,p,rv,name):
     i=d.searchsorted(s[k]);j=t.searchsorted(s[k])
     return query(s[[k]],d[:i],local(d[:i],t[:j],p[:j]))[0]
    np.testing.assert_equal(z[k],np.stack([past(*r) for r in rec]))
   side=np.stack([oldsign(s,d,a,orig[:,i,3]) for i,(d,a) in enumerate(bank)],axis=1)
   stored.append((dict(branch=br,block=str(period)),s,z,orig,side))
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),src,check_exact=True)
 assert len(stored)==18;print('PASS K801',len(stored))
 return stored
def run():
 detail=[];mm=[];blocks=[];gate=[]
 for meta,s,z,orig,side in archive():
  flags={h:np.zeros(3,int) for h in H}
  for i,nm in enumerate(NAMES):
   for r,m,f in stats(z[:,i],orig[:,i],side[:,i]):
    if m['h']==1:detail.append(dict(**meta,ticker=nm,**r))
    mm.append(dict(**meta,ticker=nm,**m))
    flags[m['h']]+=f
  for h,y in flags.items():
   blocks.append(dict(**meta,h=h,days=len(s),sha256=hashlib.sha256(z.tobytes()).hexdigest(),**dict(zip('NWU',y))))
 for (br,h),g in pd.DataFrame(blocks).groupby(['branch','h']):
  for k in 'NWU':
   a=g[k].to_numpy()==17
   gate.append(dict(branch=br,h=h,channel=k,wins=sum(a[:-1]),outer=int(a[-1]),passed=int(a[-1] and sum(a[:-1])*4>=3*(len(a)-1))))
 for tag,rec in [('detail',detail),('moments',mm),('blocks',blocks),('gate',gate)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
