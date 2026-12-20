"""Check the S5-06 written claims with the eight printed appendices, without market access."""
from pathlib import Path
import json,re,hashlib
from decimal import Decimal as D
from functools import lru_cache
if not __debug__:
    raise ValueError('checks required')
s=Path(__file__).resolve().parents[1]/'report06'
def checked(path,pin):
    b=path.read_bytes()
    assert hashlib.sha256(b).hexdigest()==pin
    return b.decode()
links={}
for name,pin in [('tables','310c977ce2b7ee3a2a8de14ff3dcd1427711484a1f597992e48ec5d7778d2ca4'),('narrative','ffef847c01e782ff73a8bd474734d7e8b8b043a5553d3b20f46fe8e2118a5d88')]:
    rows=list(map(json.loads,checked(s.parent/f'audit06/{name}_R_01.jsonl',pin).splitlines()))
    assert len(rows)==3 and [r['event'] for r in rows][::2]==['START','SUCCESS']
    assert all(r['calls']==0 for r in rows)
    links.update(rows[1 if name=='tables' else -1]['sha'])
assert len(links)==8
@lru_cache(maxsize=12)
def page(f):
    return checked(s/f,links[f]) if f in links else (s/f).read_text()
def table(f):
    return [[x.strip() for x in line.split('|')[1:-1]] for line in page(f).splitlines() if line.startswith('| ')]
t=table('REPORT.md')
path=table('PATH.md')
pairs=table('PAIRS.md')
changes=table('CHANGES.md')
assert len(t)==12
n=0
for j,k in enumerate('ABC'):
    r,=[r for r in path if r[:2]==[k,'R']]
    assert t[j+1]==[k,*r[2:7],r[-3],r[-1]],(t[j+1],r)
    n+=7
    name=k+'−'+['TA','BY','TC'][j]
    v,=[r for r in pairs if r[0]==name]
    lost=sum(int(r[5]) for r in changes if r[0]==name)
    assert t[j+5]==[name,str(lost),*v[1:6]]
    n+=6
    v,=[r for r in pairs if r[0]=='E_'+k+'−E_REF']
    assert v[2].startswith('−') and t[j+9]==['E_'+k,v[1],v[2][1:],*v[3:6]]
    n+=5
assert n==54
support=[r for r in table('SUPPORT.md') if len(r)==13 and r[0]!='Отбор']
for rows,length,ok,w,total,stable,changed in [(support[:44],44,26,12,482,228,52),(support[44:],36,10,4,176,90,30)]:
    assert len(rows)==length
    assert sum(r[7]=='+' for r in rows)==ok and sum(r[7]=='+' and r[9]=='+++' for r in rows)==w
    assert sum(int(r[10].split('/')[0]) for r in rows)==total
    assert sum(int(r[11]) for r in rows)==stable and sum(int(r[12]) for r in rows)==changed
    assert all(x[1:]==y[1:] for x,y in zip(rows[:length//2],rows[length//2:]))
assert sum(r[6]=='0' for r in support)==12
assert sum(int(r[2]) for r in path if len(r)==13 and r[1]=='R')==76410
files=[*links,'REPORT.md','VERIFY.md','REVISION.md']
urls=set()
for f in files:
    assert len(page(f).splitlines())<=500
    for dest in re.findall(r'\]\(([^)]+)\)',page(f)):
        p=s/dest.split('#')[0]
        assert p.is_file(),(f,dest)
        urls.add(p.resolve())
for text in page('VERIFY.md').splitlines():
    if text.startswith('| [') and re.fullmatch(r'[0-9a-f]{64}',text.split('|')[-2].strip()):
        p=s/re.search(r'\]\(([^)]+)\)',text).group(1)
        pin=text.split('|')[-2].strip()
        checked(p,pin)

def number(value):
    return D(value.replace(',','.').replace('−','-'))

risk=table('RISK.md')
rows=[r for r in risk if r[0]=='B−BY' and r[1] in ('16','128')]
assert len(rows)==2
for value,raw,nmax,holm in [(128,8,8,24),(16,2,2,6)]:
    q,=[r for r in rows if int(r[1])==value]
    assert list(map(int,q[3:6]))==[raw,holm,nmax]
    assert D(20978)/value>1
    assert number(q[6])==1

clock=[r for r in path if len(r)==14 and r[0] in ('A','B','C') and r[1] in ('R1','R2')]
assert len(clock)==6 and all(number(r[12])==310 for r in clock)
for j,r in enumerate(t[1:4]):
    gross=number(r[-2])
    count=int(r[1])
    assert gross-number(r[-1])==10
    hurdle=10+D('12.6')*D('1700.85')/count
    assert round(hurdle,2)==[D('233.24'),D('233.24'),D('160.92')][j]
    arithmetic=count*gross/D('1700.85')/7
    assert round(arithmetic,3)==[D('.052'),D('-.135'),D('.033')][j]
    expected=number(t[j+9][1])
    assert abs(arithmetic*7-expected)<D('.0001')
assert round(number(t[6][3])*100/number(t[6][4]),1)==D('73.1')
assert round(number(t[7][3])*100/number(t[7][4]),1)==D('61.6')
assert re.findall(r'^(\d+)\. \*\*',page('REVISION.md'),re.M)==list('123456789')
print("PASS",n,len(links),len(urls),len(files),len(support),len(rows),len(clock))
