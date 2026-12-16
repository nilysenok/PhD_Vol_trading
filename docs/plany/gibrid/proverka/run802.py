from pre801 import *
from core802 import *
card='docs/plany/gibrid/kartochki/K805_krug802.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','3ffdf2fbf:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}802.csv'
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
 seal('SYNTH802.txt');seal('PREFREEZE801.txt');seal('FREEZE801.txt')
 assert (D/'TEST802_0.txt').read_text().endswith('OK\n')
 keys=['branch','block','h']
 ledger=pd.read_csv(D/'ledger801.csv',usecols=keys+['rule','sha256','days'],dtype={'block':str}).set_index(keys+['rule'])
 supp=load(D/'support801.csv').set_index(keys+['signal'])
 gate=load(D/'gate801.csv');assert gate.passed.all() and len(gate)==30
 rows=[]
 for meta,bank,s,F,axes,raw in archive():
  key=tuple(meta.values())
  h=meta['h']
  rec=next(coverage(bank,h))
  assert supp.loc[key+('A',)].to_dict()=={k:v for k,v in rec.items() if k!='signal'}
  p=pressure(bank,h)
  for rule,arr in [('B',F[:,:,0]),('XP',F[:,:,1]),('AP_X',F[:,:,1]/(1+F[:,:,1]*p))]:
   line=ledger.loc[key+(rule,)]
   assert line.days==len(s) and hashlib.sha256(arr.astype('<f8').tobytes()).hexdigest()==line.sha256
  rows.append((meta,p,s,F,axes,raw))
 assert len(rows)==54
 print('PASS 54 A, 54 B, 54 XP, 54 AP_X',flush=True)
 return rows
def run():
 L=[];G=[];D0=[]
 for key,p,s,F,axes,raw in prepare():
  y,v,_=label(raw,s,key['h'])
  ok,w=m17(y)
  q=bound(F[:,:,0][ok],F[:,:,1][ok],y[ok],p[ok])
  L.append(dict(**key,**aggregate(q,w,np.ones(len(w),bool))))
  if 'Q' in key['block']:continue
  t=np.array([[base(rv[:ix])[1] for ix in ds.searchsorted(s)] for ds,rv in axes]).T
  for axis,a in [('ticker',np.asarray(NAMES)),('month',s.astype('datetime64[M]').astype(str)[:,None]),('t',t)]:
   x=np.broadcast_to(a,t.shape)[ok]
   subs=[dict(**key,axis=axis,key=str(k),**aggregate(q,w,x==k)) for k in np.unique(x)]
   for f in [*q,'n']:assert abs(sum(j[f] for j in subs)-L[-1][f])<1.e-11
   G.extend(subs)
 table=pd.DataFrame(L)
 assert len(table)==54
 old=load(D/'ledger801.csv').set_index(['branch','block','h','rule']).loss.unstack()
 idx=table.set_index(['branch','block','h'])
 chk=(idx.P-(old.XP-old.AP_X)).abs().max()
 print('K804 P',chk)
 assert chk<1.e-11
 for (br,h),u in table.groupby(['branch','h']):
  for r in ['D','R','A','RD','RA']:
   den=u['F' if len(r)==1 else 'R']
   hits=((den>1e-12)&(u[r]-.5*den>1e-12)).to_numpy()
   wins=sum(hits[:-1])
   D0.append(dict(branch=br,h=h,rule=r,wins=wins,outer=int(hits[-1]),passed=int(hits[-1] and 4*wins>=3*(len(hits)-1))))
 for tag,rec in [('summary',L),('groups',G),('decision',D0)]:output(tag,rec)
 print('PASS')
if __name__=='__main__':run()
