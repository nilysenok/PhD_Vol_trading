from run780 import D,P,repo,seal,load,pd,subprocess,hashlib,stream
from core781 import *
card='docs/plany/gibrid/kartochki/K784_krug781.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','7d1c44948:'+card],cwd=D)
def output(tag,rec):
 f=D/f'{tag}781.csv'
 t=pd.DataFrame(rec)
 if "block" in t and tag!="clock":
  q=t[t.block.str.startswith('2015')].drop(columns='branch')
  pd.testing.assert_frame_equal(q.iloc[:len(q)//2].reset_index(drop=True),q.iloc[len(q)//2:].reset_index(drop=True),check_exact=True)
 else:print(t.to_string(index=False))
 buf=t.to_csv(index=False).encode()
 if f.exists():assert f.read_bytes()==buf
 else:f.write_bytes(buf)
 print(tag,len(t),hashlib.sha256(buf).hexdigest())
def verified():
 seal('SYNTH781.txt');seal('FREEZE780.txt')
 assert (D/'TEST781_1.txt').read_text().endswith('OK\n')
 ref=load('clock780.csv').set_index(['branch','block','h'])
 sums=pd.read_csv('moment780.csv',dtype=str).set_index(['branch','block','h','channel'])
 bank=[]
 for key,record,r,b,c in stream():
  br,block,h=key.values();k=(br,block,h)
  for col,v in record.items():
   if col not in key:
    assert pd.isna(ref.at[k,col]) if v=='' else ref.at[k,col]==v
  d=b-h-1
  assert (r[b,:,0]==(d+2)[:,None]).all() and (r[d,:,0]>0).all()
  a=r[d,:,1].astype(object);z=r[b,:,1].astype(object)
  R=a.T@z
  p=R.sum();u=17*sum(R.diagonal())
  for j,m in zip('PQD',[p,u-p,u]):
   assert int(sums.at[(br,block,str(h),j),'b1'])==m
  bank.append((key,a,z,d,b))
 return bank
def run():
 rows=[];names=[];gate=[]
 for tag,a,z,d,b in verified():
  r,q=study(a,z,d,b)
  rows.extend(dict(**tag,**e) for e in r)
  names.extend(dict(**tag,**e) for e in q)
 for (br,h,k),t in pd.DataFrame(rows).groupby(['branch','h','channel']):
  rec=dict(branch=br,h=h,channel=k)
  for v in 'RCZ':
   rec[v+'_outer'],rec[v+'_count'],rec[v]=judge(t[v].tolist())
  gate.append(rec)
 assert (len(rows),len(names),len(gate))==(1026,16524,114)
 output('main',rows);output('names',names);output('gate',gate);print('PASS')
if __name__=='__main__':run()
