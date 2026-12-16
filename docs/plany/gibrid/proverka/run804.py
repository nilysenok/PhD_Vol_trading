from pre801 import D,P,repo,INPUT,subprocess,load,seal,hashlib,pd,source
from core804 import *
card='docs/plany/gibrid/kartochki/K807_krug804.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','0308e200b:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}804.csv'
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
 seal('SYNTH804.txt');seal('PREFREEZE801.txt');seal('FREEZE801.txt')
 assert (D/'TEST804_0.txt').read_text().endswith('OK\n')
 keys=['branch','block','h']
 ledger=pd.read_csv(D/'ledger801.csv',usecols=keys+['rule','sha256','days'],dtype={'block':str}).set_index(keys+['rule'])
 INPUT.clear();count=0
 for br,year in [('full',2016),('T2019',2018)]:
  axes,seq,raw=source(year,br)
  raw=raw.loc[raw.date.dt.year<year]
  days=np.unique(raw.date.to_numpy(dtype='datetime64[D]'))
  s14=days[(days>=np.datetime64('2014-10-01'))&(days<np.datetime64('2015-01-01'))]
  past={h:{k:[] for k in 'GBU'} for h in H}
  for b,s,F in [('2014Q4',s14,None),*seq]:
   if 'Q' in b:
    q=np.array([[base(rv[:ix])[0] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
    for ix in [0,-1]:
     B=np.array([base(rv[ds<s[ix]])[0] for ds,rv in axes])
     np.testing.assert_equal(B,q[ix])
   for h in H:
    meta=dict(branch=br,block=b,h=h)
    if F:yield meta,past[h],s[0]
    if 'Q' not in b:continue
    if F:
     for rule,arr in [('B',F[h][:,:,0]),('XP',F[h][:,:,1])]:
      line=ledger.loc[tuple(meta.values())+(rule,)]
      assert line.days==len(s) and hashlib.sha256(arr.astype('<f8').tobytes()).hexdigest()==line.sha256
      count+=1
     assert abs(q/F[h][:,:,0]-1).max()<1e-11
    a,g=part(s,F[h] if F else q[:,:,None],h,raw.loc[raw.date<=pd.Timestamp(s[-1])])
    past[h]['U'].append(a)
    if F:
     past[h]['B'].append(a);past[h]['G'].append(g)
 pd.testing.assert_frame_equal(pd.DataFrame(INPUT),load(D/'source636.csv'),check_exact=True)
 assert count==96;print('PASS B and XP',count)
def run():
 people=[];pairs=[];tot=[];wins=[];decision=[]
 for key,past,c in history():
  a,b,q,r=analyze(key,past,c)
  people.extend(a);pairs.extend(b);tot.append(q);wins.append(r)
 for (br,h),u in pd.DataFrame(wins).groupby(['branch','h']):
  for r in ['JG','JB','JU','B','S']:
   hit=u[r].to_numpy();cnt=int(hit[:-1].sum())
   decision.append(dict(branch=br,h=h,rule=r,wins=cnt,outer=int(hit[-1]),passed=int(hit[-1] and cnt*4>=3*(len(hit)-1))))
 assert (len(people),len(pairs),len(tot),len(decision))==(2754,7344,54,30)
 for tag,rec in [('personal',people),('pairs',pairs),('summary',tot),('decision',decision)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
