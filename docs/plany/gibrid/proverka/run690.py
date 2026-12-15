from core690 import *
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
def read():
 path=root.parent/'g006/checks/s51a'
 key='out_05/FREQUENCIES.csv'
 h=hashlib.sha256((path/key).read_bytes()).hexdigest()
 assert (h+'  '+key) in (path/'FROZEN_OWN.sha256').read_text().splitlines()
 assert h=='aa5c48038a4e9ac9fd9a90719356ddf7a36dc5b08c1d7da932d00589ea48abcf'
 print('input',h)
 D={};caps={};seen=set();n=neg=0
 with (path/key).open() as f:
  for row in csv.DictReader(f):
   k=date.fromisoformat(row['release'])
   stamp=datetime.strptime(row['capture'],'%Y%m%d%H%M%S').replace(tzinfo=UTC)
   t=datetime.strptime(row['availability_utc'],'%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=UTC)
   assert 2014<=k.year<=2018 and k<=stamp.date() and unlock(stamp)==t
   assert caps.setdefault(k,stamp)==stamp
   y,x,r=[int(row[a]) for a in ('year','rate8','count')]
   assert r>0 and (k,y,x) not in seen and y in (k.year,k.year+1)
   seen.add((k,y,x));n+=r;neg+=r*(x<0)
   D.setdefault(k,(stamp.date(),{}))[1].setdefault(y,[]).extend([x]*r)
 check=(len(D),len(set(map(quarter,D))),sum(len(a) for _,a in D.values()),len(seen),n,neg)
 print('source',check)
 assert check==(20,20,40,215,660,2)
 return D
if __name__=='__main__':
 assert 'OK' in (root/'TEST690_0.txt').read_text()
 e,s=pipeline(read())
 assert len(s)==54
 for key,t in [('events',e),('support',s)]:
  with (root/(key+'690.csv')).open('x') as f:
   writer=csv.DictWriter(f,fieldnames=list(t[0]),lineterminator='\n')
   writer.writeheader();writer.writerows(t)
  print(key,len(t))
 for b in ['full','T2019']:
  for c in 'SVA':
   t=[a for a in s if a['branch']==b and a['channel']==c]
   print(b,c,sum(a['active'] for a in t[:-1]),t[-1])
