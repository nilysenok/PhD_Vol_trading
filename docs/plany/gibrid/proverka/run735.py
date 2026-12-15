from core735 import *
from run592 import D,P,repo,read,INPUT,subprocess,pd
import hashlib
card='docs/plany/gibrid/kartochki/K738_krug735.md'
assert (repo/card).read_bytes()==subprocess.check_output(['git','show','dbf67b8e7:'+card],cwd=D)
def source(end):
 raw=read(end)
 return raw.loc[raw.date.dt.year==2014,['ticker','date','rv']].reset_index(drop=True)
def write(tag,entries):
 p=D/f'{tag}735.csv'
 buf=pd.DataFrame(entries).to_csv(index=False).encode()
 if p.exists():assert buf==p.read_bytes()
 else:
  with p.open('xb') as f:f.write(buf)
 print(tag,len(entries),hashlib.sha256(buf).hexdigest())
def run():
 subprocess.run(['shasum','-a','256','-c','SYNTH735.txt'],cwd=D,check=True)
 assert '\nOK\n' in (D/'TEST735_0.txt').read_text()
 first=source(2016);other=source(2018)
 pd.testing.assert_frame_equal(first,other,check_exact=True)
 src=D/'source636.csv'
 assert hashlib.sha256(src.read_bytes()).hexdigest()+'  '+src.name in (D/'SHA636.txt').read_text()
 assert pd.DataFrame(INPUT).to_csv(index=False).encode()==src.read_bytes()
 print('signed cuts',len(INPUT),'2014',len(first))
 pairs=panel(first)
 for d,t in [min(pairs),max(pairs)]:
  reduced=panel(first[first.date<=pd.Timestamp(t)])
  assert reduced=={(l,r):v for (l,r),v in pairs.items() if r<=t}
 group=defaultdict(list);counts=[];values=[]
 for (d,t),rows in pairs.items():
  g=joint(*rows[:2])
  group[g['k'],g['m']].append(g['z'])
  counts.append(dict(d=d,next=t,**g))
  for name,(a,f,r,b) in zip(NAMES,zip(*rows)):
   values.append(dict(d=d,ticker=name,a=a,f=f,r=r,g=b))
 mixed=[v for v in group.values() if len(set(v))>1]
 summary=[dict(n=len(pairs),variable=sum(c['hi']>c['lo'] for c in counts),changed=sum(c['z']!=c['shift'] for c in counts),groups=len(mixed),rows=sum(map(len,mixed)))]
 out=[]
 for spec,part,rows in report(pairs):
  p=profile(rows,spec) if len(rows)>=22 else None
  for i,name in enumerate(NAMES):
   status='SHORT' if len(rows)<22 else 'FLAT' if p is None else 'OK'
   base=dict(spec=spec,part=part,n=len(rows),ticker=name)
   if p is None:out.append(dict(**base,status=status));continue
   b,l=p[i];sol=solve(i,p)
   if sol is None:out.append(dict(**base,b=b,l=l,status='RANK'));continue
   j,k,h,u,v,w,num,den=sol
   out.append(dict(**base,b=b,l=l,status=status,j=NAMES[j],k=NAMES[k],h=NAMES[h],w1=u,w2=v,w3=w,den=den,num=num))
 for tag,rec in [('pairs',counts),('values',values),('profile',out),('summary',summary)]:write(tag,rec)
 print(summary)
 print(Counter((a['spec'],a['part'],a.get('num')==a.get('den')) for a in out if len(a['part'])<10))
 print('PASS')
if __name__=='__main__':run()
