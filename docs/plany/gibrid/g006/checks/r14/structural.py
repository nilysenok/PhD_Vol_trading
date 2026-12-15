"""Additional synthetic checks of registered indexing and maturity protocol."""
import unittest,numpy as np
from kernel import *
class Structural(unittest.TestCase):
 def test_maturity_and_fixed_query(self):
  d=np.datetime_as_string(np.arange(np.datetime64('2014-06-09'),np.datetime64('2015-03-01')))[::2]
  y=[Q((i*i%41)+1,1000) for i in range(len(d))];cut=d[120]
  records=[at(d,y,'AFLT',s) for s in d]
  ix=[j for j,r in enumerate(records) if r['ok'] and j+22<len(d) and d[j+22]<cut]
  self.assertTrue(all(d[j+22]<cut for j in ix));self.assertNotIn(98,ix)
  model=fit([records[j] for j in ix],[y[j+22] for j in ix])
  mutated=y[:120]+[Q(999)]*(len(y)-120)
  history=[at(d,mutated,'AFLT',s) for s in d]
  other=fit([history[j] for j in ix],[mutated[j+22] for j in ix])
  query=d[120];self.assertEqual(predict(model,at(d,y,'AFLT',query)),predict(other,at(d[:120],y[:120],'AFLT',query)))
  self.assertEqual(model['means'],other['means'])
 def test_no_calendar_fill_and_named_independence(self):
  d=np.array(['2014-01-01','2014-01-09','2014-01-10']);y=[Q(1),Q(2),Q(3)]
  self.assertEqual(at(d,y,'AFLT','2014-01-08')['E'],[Q(1)]*3)
  self.assertEqual(at(d,y,'AFLT','2014-01-09')['E'],[Q(1)]*3)
  self.assertEqual(at(d,y,'AFLT','2014-01-11')['E'],[Q(2)]*3)
 def test_zero_label_and_intercept_only(self):
  rec={'W':[Q()]*22,'g':1,'z':[1,1,1],'t':[0,0,0],'E':[Q(1),Q(2),Q(3)],'ok':True}
  m=fit([rec]*22,[Q()]*22);p=predict(m,rec)
  for rule in MODELS:
   self.assertEqual(p['mu'][rule],0);self.assertEqual(p['codes'][rule],5);self.assertEqual(p['levels']['L'+rule],1)
 def test_exact_deletion_thresholds(self):
  r=[Q(5)]+[Q(1)]*4+[Q(1)]*17+[Q(3)]*41
  self.assertEqual(state(r)['m'],0);self.assertEqual(state(r)['z'][1],1)
  r=[Q(2)]*5+[Q(19,2)]+[Q(1)]*16+[Q(3)]*41
  self.assertEqual(state(r)['t'][1],1)
  a,b=state(r)['a'],state(r)['b'];M=max([((5*a-x)/4-b) for x in r[:5]]+[(a-(17*b-x)/16) for x in r[5:22]])
  self.assertEqual(M,2*abs(a-b))
if __name__=='__main__':unittest.main(verbosity=2)
