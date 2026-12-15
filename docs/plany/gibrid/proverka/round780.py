from run780 import *
from decimal import Decimal as T
seal('FREEZE780.txt')
doc=(P/'deep_780/ANALIZ.md').read_text()
m=pd.read_csv('moment780.csv',dtype=str)
for t in m.itertuples():
 if t.block not in ['2016','2018']:continue
 assert int(t.B)==int(t.C) and t.b1==t.c1
 if t.h!='22':continue
 vals=[T(k)/(N*int(n)) for k,n in [(t.old2,t.old),(t.old3,t.old),(t.c1,t.C),(t.c2,t.C)]]
 data=[t.block,t.channel,*[f'{z:.6f}'.replace('.',',').replace('-','−') for z in vals]]
 assert any(s.split()==data for s in doc.splitlines())
 print(*data)
 if t.block=='2016' and t.channel=='P':
  assert int(t.old2)**3>int(t.old0)*int(t.old3)**2 and t.old=='105'
  assert f'{T(t.old0)/(N*105):.6f}'=='0.321904'
print('PASS')
