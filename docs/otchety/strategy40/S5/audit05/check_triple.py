"""Verify only the two approved texts and the signed review receipt."""
import subprocess
from joint import HERE,S5,read,decode,endpoint,digest,CONTROL,D,PART
if not __debug__:
    raise ValueError('enable assertions')
job,x,y,b=map(decode,read(HERE/'joint05_01.jsonl','c4cd09439078a39444ae849f941d527007a42a4c316dbd95560344dd1b8c47c5').splitlines())
assert job['event']=='START' and job['code']==endpoint()['code'] and b['event']=='SUCCESS'
ref=subprocess.check_output(['git','show','498071b66:docs/otchety/strategy40/S6/TRIPLE03.md'],cwd=S5)
assert digest(ref)=='f90cbb7899f852db4d561969a10eb5e49e2c243886b1477f3017edd3bb41731b'
s=ref.decode()
blocks=[]
for line in s.splitlines():
 if line.startswith('| ---'):blocks.append({})
 if line.startswith('| С5'):
  cols=[q.strip() for q in line.strip('|').split('|')]
  if len(cols[0])==5: k,v=cols[0],cols[1];assert cols[2]==CONTROL[k[-2:]][v]; row=cols[3:]
  else:k,v=cols[0].split();row=cols[1:]
  blocks[-1][k[-2:],v]=[D(q.replace('−','-').replace(',','.')) for q in row]
assert list(map(len,blocks))==[6,6,6,0,8]
n=0
def check(i,k,vals):
 global n
 line=blocks[i][k]
 assert len(line)==len(vals)
 for printed,val in zip(line,vals):
  assert D(val).quantize(printed)==printed,(i,k,printed,val)
  n+=1
for z in (x,y):
 v=z['v']
 a=z['books']['E_REF']
 for k in 'ABC':
  q=z['books'][k]; e=z['books']['E_'+k]
  w=z['comparison'][k]['wide']['R']
  m=z['comparison'][k]['evening']['R']
  check(0,(v,k),[q[j] for j in ('trades','gross','fee','net','xs','k','unit','required')])
  check(1,(v,k),[w['gross'],-D(w['fee']),w['net'],w['xs']])
  check(2,(v,k),[e['trades'],e['net'],m['net'],m['xs'],m['k']]+[D(e[j])-D(a[j]) for j in ('exposure','dd')])
  assert all(D(e[j])<D(a[j]) for j in ('sh','annual','dd','days'))
  check(4,(v,k),[e[j] for j in ('sh','annual','dd','days')])
 check(4,(v,'E_REF'),[a[j] for j in ('sh','annual','dd','days')])
print('Сверено',n,'чисел')
assert n==146
text=subprocess.check_output(['git','show','1a6d78e69:docs/otchety/strategy40/TRIPLE03_AUDIT.md'],cwd=S5)
assert digest(text)=='86d2fe4b6f8f697d915dbc4de36592e7f3e3fdf10546717676278534281e77aa'
rows=[q.strip('|').split('|') for q in text.decode().splitlines() if q.startswith('| С5')]
def number(v):return D(v.strip().replace('−','-').replace(',','.'))
assert len(rows)==6
for v in rows:
 z={'С5‑04':x,'С5‑05':y}[v[0].strip()]
 q=z['comparison'][v[1].strip()[-1]]['evening']
 for j,g in enumerate(PART):
  a,b=map(number,v[2+j*2:4+j*2])
  assert a==D(q[g]['net']).quantize(a) and a<b<0
print('PASS',len(rows)*2,'разностей по частям')
