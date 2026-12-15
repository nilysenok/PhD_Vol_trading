from review707 import *
doc=(P/'deep_707/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
tab=doc.decode().split('```')[1].strip().splitlines()[1:]
assert len(tab)==len(NAMES)
for line,name in zip(tab,NAMES):
 x=sub[sub.ticker==name]
 assert [name,*map(str,[x.days.sum(),x.complete.sum(),x.run.max(),x.S_ok.sum(),x.L_ok.sum()])]==line.split()
for mode,expected in [('S',[1507,2365,2151,2783]),('L',[992,2071,1730,2508])]:
 assert sub.groupby('year')[mode+'_ok'].sum().tolist()==expected
 assert (a[mode+'_price']==a[mode+'_ok']).all()
 for yr,n,pooled in [('2016',12,99),('2018',14,529)]:
  z=b[(b.block==yr)&(b['mode']==mode)&(b.h==22)]
  assert z.active.sum()==n and (mode=='S' or (z.pooled==pooled).all())
assert miss.miss0==142 and miss.miss28==673
assert sub.groupby('year').complete.sum()[2017]>sub.groupby('year').complete.sum()[2016]
log=(P/'deep_707/check_707.txt').read_text()
assert '6 passed' in log
for tag in ['annual','gate','support']:
 data=(P/('early_707/'+tag+'.csv')).read_bytes()
 assert f'{tag} {len(data)} {hashlib.sha256(data).hexdigest()}' in log
print('PASS')
