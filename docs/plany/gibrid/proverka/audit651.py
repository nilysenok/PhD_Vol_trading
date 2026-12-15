from score651 import *
def get(tag):return load(D/(tag+'651.csv'))
x=get('balance')
print('totals',x.groupby(['channel']).ready.sum(),x.v.min(),x.v.max())
for j in 'RLEGUC':
 print(j,'avg',abs(x['mean'+j]).max(),'budget',abs(x['error'+j]).max(),'scale',x['rms'+j].max())
 assert abs(x['mean'+j]).max()<1.e-10 if j!='G' else abs(x.meanG).max()>1.e-12
 assert abs(x['error'+j]).max()<1.e-10 if j in 'RLG' else abs(x['error'+j]).max()>1.e-12
assert abs(x.rmsR-x.rmsU).max()<1.e-12
p=get('params')
print('piv',p.groupby(['branch','block','h','rule']).varying.sum().value_counts())
assert p.kkt.max()<1.e-10
for b in ['2016','2018']:
 d=x[x.block==b]
 print(b,d.v.min(),d.v.max(),d.ready.sum(),d.eta.max())
 print(d.groupby(['h','channel'])[['rmsR','rmsE','errorE','meanG']].mean())
print('PASS')
