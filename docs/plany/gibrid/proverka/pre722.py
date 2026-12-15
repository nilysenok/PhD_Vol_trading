from run721 import *
from core722 import *
card='docs/plany/gibrid/kartochki/K725_krug722.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','7b33e4879:'+card],cwd=D)
def frozen(tag):subprocess.run(['shasum','-a','256','-c',tag],cwd=D,check=True)
def write(tag,x):pd.DataFrame(x).to_csv(D/(tag+'722.csv'),index=False,mode='x')
def approvals(rows):
 out=[]
 for (br,ch),g in pd.DataFrame(rows).groupby(['branch','channel']):
  model=g.groupby('block',sort=False).active.min().values
  w=model[:-1].sum();n=len(model)-1;o=model[-1]
  out.append(dict(branch=br,signal=ch,n=n,wins=w,outer=o,passed=int(w*4>=n*3 and o)))
 return out
def feature(ax,days,F):
 B=centres(ax,days);f,z=shape(F,B)
 for ix in [0,-1]:
  cut=days[ix];sub=[(t[t<cut],y[t<cut]) for t,y in ax]
  flag,stats=shape(F[[ix]],centres(sub,days[[ix]]))
  np.testing.assert_equal(flag,f[[ix]]);np.testing.assert_equal(stats,z[[ix]])
 return z
def prepare():
 frozen('SYNTH722.txt');frozen('FREEZE721.txt')
 assert '\nOK\n' in (D/'TEST722_0.txt').read_text() and (D/'GUARD722.txt').read_text().endswith('PASS 6/6 XP\n')
 blocks,log=pre()
 pd.testing.assert_frame_equal(log,load(D/'archive720.csv'),check_exact=True)
 panel=load(D/'panel721.csv.gz')
 rows=[]
 for br,(ax,data) in blocks.items():
  history=np.empty((0,17,len(cols)));s=np.array([],dtype='datetime64[D]')
  for b,days,F in data:
   cut=np.datetime64(pd.Period(b).start_time,'D')
   z=feature(ax,days,F)
   ref=panel[(panel.branch==br)&(panel.block==b)]
   np.testing.assert_equal(ref.date.values,days.astype(str).repeat(17))
   np.testing.assert_equal(ref.ticker.values,np.tile(NAMES,len(days)))
   np.testing.assert_equal(ref[cols].values,z.reshape(-1,len(cols)))
   V=calendar(s,[t for t,y in ax],cut)
   for ix in [0,-1]:
    small=[t[t<days[ix]] for t,y in ax]
    np.testing.assert_equal(calendar(s,small,cut),V)
   rows+=support(dict(branch=br,block=b),V,history,z)[0]
   history=np.concatenate((history,z));s=np.r_[s,days]
 gate=approvals(rows);print(pd.DataFrame(gate))
 write('support',rows);write('gate',gate)
 print('PASS' if min(t['passed'] for t in gate) else 'STOP')
if __name__=='__main__':prepare()
