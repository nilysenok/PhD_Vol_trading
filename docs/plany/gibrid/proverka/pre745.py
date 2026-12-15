from core743 import *
from run742 import D,P,repo,read,INPUT,subprocess,load,seal,hashlib,axis
card='docs/plany/gibrid/kartochki/K748_krug745.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','31773771d:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}745.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert buf==f.read_bytes()
 else:
  with f.open('xb') as a:a.write(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def stream():
 seal('SYNTH745.txt');seal('FREEZE742.txt')
 assert '\nOK\n' in (D/'TEST745_0.txt').read_text()
 masks=load(D/'masks742.csv').set_index(['branch','block'])
 cov=load(D/'coverage742.csv').set_index(['branch','block','h'])
 INPUT.clear()
 for br,y in [('full',2016),('T2019',2018)]:
  raw=read(y)
  if br=='full':prev=raw
  else:pd.testing.assert_frame_equal(prev,raw[raw.date.dt.year<=2016].reset_index(drop=True),check_exact=True)
  ax=axis(raw);archive={h:[] for h in H}
  for period in [pd.Period('2014'),*pd.period_range('2015Q1',f'{y-1}Q4',freq='Q'),pd.Period(str(y))]:
   b=str(period)
   s=np.unique(raw[(raw.date>=period.start_time)&(raw.date<=period.end_time)].date.to_numpy(dtype='datetime64[D]'))
   m=morning(ax,s)
   assert hashlib.sha256(m.tobytes()).hexdigest()==masks.at[(br,b),'sha256']
   X=predictors(m)
   for ix in [0,-1]:
    small=[(d[d<s[ix]],r[d<s[ix]]) for d,r in ax]
    np.testing.assert_equal(predictors(morning(small,s[[ix]])),X[[ix]])
   hist={h:past(archive[h],s[0]) for h in H} if b!='2014' else {}
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    if hist:yield meta,s,([d.astype(int) for d,y in ax],int(np.datetime64(period.start_time,"D").astype(int))),hist,None
    rows,*elements=paths(ax,s,h,m,raw)
    pd.testing.assert_frame_equal(pd.DataFrame(rows),cov[(cov.index.get_level_values(0)==br)&(cov.index.get_level_values(1)==b)&(cov.index.get_level_values(2)==h)].reset_index(drop=True),check_exact=True,check_like=True)
    data=form(s,h,X,*elements)
    if hist:yield meta,s,([d.astype(int) for d,y in ax],int(np.datetime64(period.start_time,"D").astype(int))),hist,data
    if str(y)!=b:archive[h].append(data)
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(src),check_exact=True)
def run():
 supp=[];gate=[]
 for meta,s,X,hist,cur in stream():
  if cur is None:continue
  p=np.bincount(cur[1],minlength=17).min()
  z=status(hist[meta['h']],None)
  supp.append(dict(**meta,**z,personal=p,active=int(z['days']>=22 and z['names']==17 and p>0)))
 for (br,h),q in pd.DataFrame(supp).groupby(['branch','h']):
  k=q.active.iloc[:-1].sum()
  out=q.active.iloc[-1]
  gate.append(dict(branch=br,h=h,wins=k,outer=out,passed=int(k*4>=3*(len(q)-1) and out)))
 output('support',supp);output('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':run()
