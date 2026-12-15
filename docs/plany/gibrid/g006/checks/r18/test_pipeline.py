import unittest
from datetime import date,timedelta
from pipeline18 import issue_block,target,label,eval_mask
from composition import NAMES
from test_core import query

class PipelineTests(unittest.TestCase):
    def test_target_never_compresses_zero(self):
        days=[str(date(2015,1,1)+timedelta(days=i))for i in range(40)]
        values=[1.]*40;values[1]=0.;values[22]=0.
        self.assertEqual(target(days,values,days[0]),(days[22],0.))
        self.assertIsNone(target(days,values,'2014-12-31'))
    def test_hypothetical_queries_need_no_current_row(self):
        qq=[dict(query(),ticker=n,s='2016-01-05')for n in NAMES]
        models,out=issue_block([],qq,'2016-01-01','E2016')
        self.assertEqual(len(out),17);self.assertEqual(out[0]['answer']['mu'],[qq[0]['B']]*4)
        axes={n:(['2016-01-06'],[1.])for n in NAMES}
        self.assertEqual(label(out,axes),[]);self.assertEqual(len(out),17)
    def test_target_info_cannot_leak_to_issue(self):
        q=dict(query(),ticker='AFLT',s='2016-01-05',Y=999.)
        with self.assertRaises(ValueError):issue_block([],[q],'2016-01-01','E2016')
    def test_eval_two_ends_same_block(self):
        r=dict(real=True,s='2016-12-01',tp='2017-01-02',Y=1.)
        self.assertFalse(eval_mask(r,'2016-01-01','2017-01-01'))
    def test_duplicate_query_stop(self):
        q=dict(query(),ticker='AFLT',s='2016-01-05')
        with self.assertRaises(ValueError):issue_block([],[q,q],'2016-01-01','E2016')

if __name__=='__main__':unittest.main()
