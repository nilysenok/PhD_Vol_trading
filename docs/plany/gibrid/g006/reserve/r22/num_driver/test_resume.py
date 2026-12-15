"""Checks against own first closed synthetic route, never historical outputs."""
import unittest,json
from bootstrap import HERE
from sinks import resume_blocks,LegacySink

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hashlib
        cls.path=HERE/'SYNTHETIC_ROUTE_01/CHECKPOINT_01.json'
        cls.sha=hashlib.sha256(cls.path.read_bytes()).hexdigest()
        cls.value=json.loads(cls.path.read_bytes())
    def test_exact_closed_prefix(self):
        out=resume_blocks(self.path,self.sha,self.value['code_sha256'],self.value['inputs_sha256'])
        self.assertEqual(list(out),['E2016_2015Q1'])
    def test_changed_code(self):
        with self.assertRaises(AssertionError):resume_blocks(self.path,self.sha,'0'*64,self.value['inputs_sha256'])
    def test_changed_inputs(self):
        with self.assertRaises(AssertionError):resume_blocks(self.path,self.sha,self.value['code_sha256'],'0'*64)
    def test_changed_checkpoint_sha(self):
        with self.assertRaises(AssertionError):resume_blocks(self.path,'0'*64,self.value['code_sha256'],self.value['inputs_sha256'])
    def test_missing_stream(self):
        s=LegacySink(streams={('issuance','E2016','2015Q1'):'a'*64})
        with self.assertRaises(AssertionError):s.finish({})
if __name__=='__main__':unittest.main(verbosity=2)
