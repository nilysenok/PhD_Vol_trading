from run690 import *
def sheet(name):
 with (root/(name+'690.csv')).open() as f:return list(csv.DictReader(f))
S=sheet('support');E=sheet('events')
assert sum(x['active']=='True' for x in S)==8
for br,y,counts,totals in [('full',2016,[(7,7,7,7,7,7,0),(6,6,6,4,8,8,1),(8,8,8,5,8,8,0)],[(10,846),(9,744),(12,1016)]),('T2019',2018,[(14,10,11,14,14,0,0),(13,8,9,4,16,2,3),(16,8,9,6,16,0,0)],[(18,1380),(17,1278),(20,1746)])]:
 for k,c in enumerate('SVA'):
  r=[x for x in S if x['branch']==br and x['channel']==c]
  e=[x for x in E if x['branch']==br and x['channel']==c]
  assert tuple(int(r[-1][f]) for f in 'n p q distinct deleted fail cross'.split())==counts[k]
  assert (len(e),sum(int(x['days']) for x in e))==totals[k]
  print(br,c,'passing',[x['block'] for x in r if x['active']=='True'])
  print('days before',sum(max(0,(min(date(y,1,1),date.fromisoformat(x['last'])+timedelta(days=1))-date.fromisoformat(x['first'])).days) for x in e))
  if c=='S':
   for col in ['signal','upper']:
    a=[F(x[col]) for x in e if x['first'][:4]<str(y)]
    print(col,min(a),max(a),float(min(a)),float(max(a)))
print('PASS')
