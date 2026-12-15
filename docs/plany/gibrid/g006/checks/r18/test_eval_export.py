import unittest
import test_replay_integration as integration
from ledger18 import block
from public18 import canonical
from timeline import blocks
from validate_eval18 import validate

class ExportTests(unittest.TestCase):
    def test_artificial_complete1728_certificate_registry(self):
        rr,models=integration.IntegrationTests().fixture();records=[]
        for branch,y in [('E2016',2016),('E2018',2018)]:
            for name,c,e in blocks(y):records.extend(canonical(block(rr,rr,models,branch,name,name==str(y),True)))
        out=validate(records);self.assertEqual(out['rows'],1728);self.assertEqual(out['attempts'],144)
    def test_wrong_midpoint_detected(self):
        # Full synthetic registry, then change only a printed point.
        rr,models=integration.IntegrationTests().fixture();records=[]
        for branch,y in [('E2016',2016),('E2018',2018)]:
            for name,c,e in blocks(y):records.extend(canonical(block(rr,rr,models,branch,name,name==str(y),True)))
        records[0]['m17']='999'
        with self.assertRaises(AssertionError):validate(records)

if __name__=='__main__':unittest.main()
