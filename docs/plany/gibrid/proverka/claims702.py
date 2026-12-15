from review702 import *
doc=(D/'../deep_702/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
s=doc.decode()
lines=[' '.join(l.split()) for l in s.replace('−','-').split(' ```'.strip())[1].strip().splitlines()[1:]]
assert len(lines)==6
for line,row in zip(lines,v[v.h==22].itertuples()):
 cols=[row.channel]+[format(a*1e9,'.2f').replace('.',',') for a in (row.own,row.other,row.own-row.other,row.minimum)]+[str(row.wins)]
 print(' '.join(cols))
 assert line.split()==([str(row.block)] if row.channel=='S' else [])+cols
assert len(sc)==2448 and len(co)==144
de=load(D/'decision702.csv')
assert len(de)==18 and de.passed.sum()==0
for h,letters in [(5,'VA'),(22,'SVA')]:
 for branch,out,w in [('full',1,0),('T2019',int(h==5),2)]:
  a=de[(de.h==h)&(de.channel.isin(list(letters)))&(de.branch==branch)]
  assert len(a)==len(letters) and a.outer.eq(out).all() and a.wins.eq(w).all()
assert list(de[(de.h==1)&(de.branch=='T2019')&(de.outer>0)].channel)==['S']
assert [format(x,'.2e') for x in v[(v.channel=='A')&(v.h==22)].H]==['8.47e-13','1.19e-12']
assert '5 passed' in (D/'../deep_702/tests_702.txt').read_text()
print('PASS')
