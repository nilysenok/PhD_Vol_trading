import unittest
from ledger import score
from test_accounting import sample
from timeline import NAMES
from registry import keys

class LedgerTests(unittest.TestCase):
    def test_artificial_complete_900(self):
        rows,models=sample();total=[]
        for branch,year in [('E2016',2016),('E2018',2018)]:
            from timeline import blocks
            for block,c,stop in blocks(year):
                out,dec,dates=score(rows,rows,models,block==str(year))
                total.extend((branch,block,'22',r['kind'],r['rule'],r['ticker'])for r in out)
        self.assertEqual(len(total),900);self.assertEqual(set(total),set(keys()))
    def test_no_registration_of_means_as_loss(self):
        rows,models=sample();out,_,_=score(rows,rows,models,True)
        self.assertEqual({r['rule']for r in out if r['kind']=='loss'},set(('S0','S1','SE','C0','C1','CE')))
        self.assertEqual(sum(r['attempts']for r in out),6)

    def test_empty_eval_accounting(self):
        rows,models=sample();out,dec,dates=score([],rows,models,True)
        self.assertEqual(dec['status'],'unavailable')
        self.assertEqual(len([r for r in out if r['kind']=='name']),102)
        self.assertEqual(sum(r['attempts']for r in out),6)

if __name__=='__main__':unittest.main()
