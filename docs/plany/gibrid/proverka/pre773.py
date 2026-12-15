from run771 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,stream
from core773 import *
card='docs/plany/gibrid/kartochki/K776_krug773.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','85ce0b712:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}773.csv'
 t=pd.DataFrame(rec)
 if 'block' in t:
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def prepare():
 for tag in ['SYNTH773','FREEZE771','FREEZE772']:seal(tag+'.txt')
 assert (D/'TEST773_0.txt').read_text().endswith('OK\n')
 assert load(D/'gate771.csv').fpassed.all()
 t=load(D/'gate772.csv')
 assert t.passed.all() and not t.fpassed.any()
 ref=load(D/'moments771.csv').query("part=='old'").set_index(['branch','block','h','ticker'])
 prev=load(D/'moments772.csv').query("part=='old'").set_index(['branch','block','h','ticker'])
 status=load(D/'support772.csv').set_index(['branch','block','h','signal'])
 past={}
 for meta,axes,s,x,sha,y,v,m,F in stream():
  br,b,h=meta.values();cut=np.datetime64(pd.Period(b).start_time,'D')
  days,old,dt=past.setdefault((br,h),(set(),[[] for nm in NAMES],[]))
  check(dt,cut)
  rank=div=ident=0
  for i,ticker in enumerate(NAMES):
   a=ref.loc[br,b,h,ticker];z=prev.loc[br,b,h,ticker]
   assert a.sha256==sha and a.n==z.n==len(old[i])
   rec=estimate(old[i])[0]
   assert all(float(v)==z[k] for k,v in rec.items())
   rank+=summary(np.array([t[1] for t in old[i]],dtype='<i8').reshape(-1,25))[0]['rank']
   div+=rec['divide'];ident+=rec['identified']
  active=int(len(days)>=22 and rank==div==ident==17)
  assert all(status.at[(br,b,h,k),'active']==active for k in 'SDL')
  row=dict(**meta,days=len(days),rank=rank,divide=div,identified=ident,active=active)
  yield row,meta,axes,s,x,F,y,v,old
  if 'Q' in b:
   days.update(s[(m&(x[:,:,0]==1)).any(1)]);dt.extend(v[m])
   for i in range(17):old[i]+=make(s,x,y,F,m,i)
def main():
 gate=[];support=[rec[0] for rec in prepare()]
 for (br,h),t in pd.DataFrame(support).groupby(['branch','h']):
  a=t.active.to_numpy()
  gate.append(dict(branch=br,h=h,wins=a[:-1].sum(),outer=a[-1],passed=int(a[-1] and 4*sum(a[:-1])>=3*(len(a)-1))))
 output('support',support);output('gate',gate);assert all(r['passed'] for r in gate)
 print('PASS')
if __name__=='__main__':main()
