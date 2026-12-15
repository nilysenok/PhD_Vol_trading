from run690 import *
def lookup(file,keys):
 with file.open() as f:
  t=list(csv.DictReader(f));d={tuple(row[k] for k in keys):row for row in t}
  assert len(d)==len(t)
 return d
for tag,keys in [('events',['branch','channel','release']),('support',['branch','block','channel'])]:
 a=lookup(root/(tag+'690.csv'),keys)
 b=lookup(root.parent/'early_690'/(tag+'.csv'),keys)
 assert a.keys()==b.keys(),(a.keys()-b.keys(),b.keys()-a.keys())
 errors=[]
 for key in a:
  assert a[key].keys()==b[key].keys()
  for field,x in a[key].items():
   y=b[key][field]
   if field=='active' and y in ('0','1'):y=str(y=='1')
   if x!=y:errors.append((key,field,x,y))
 print(tag,len(a),sum(map(len,a.values())),len(errors),errors[:10])
 assert not errors
print('PASS')
