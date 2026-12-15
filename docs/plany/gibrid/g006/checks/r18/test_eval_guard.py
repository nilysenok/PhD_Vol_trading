import gzip,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import eval_guard18 as guard
from timeline import blocks
from public18 import canonical
import test_replay_integration as integration
from ledger18 import block
from numeric import Expression as E
from fractions import Fraction as Q

class GuardTests(unittest.TestCase):
    def environment(self,path,stage='evaluate',admitted=True):
        token=dict(stage=stage,forecast_seal_sha256=guard.SEAL,authorization_commit='11de10ab5')
        (path/'EVALUATE_PERMISSION.json').write_text(json.dumps(token));(path/'own').mkdir()
        (path/'own/LOCK.jsonl.gz').write_bytes(b'fake');(path/'own/FORECAST_SEAL.jsonl.gz').write_bytes(b'fake')
        data=[]
        for branch,y in [('E2016',2016),('E2018',2018)]:
            for name,c,e in blocks(y):data.append(dict(branch=branch,block=name,fit_all=admitted,Uh_rows=17,Uh_names=list(map(str,range(17)))))
        for f,rows in [('supports.jsonl.gz',data),('PREPARATION.jsonl.gz',[dict(admitted=admitted,loss_attempts=0)])]:
            with gzip.open(path/'own'/f,'wt')as stream:stream.write(''.join(json.dumps(r)+'\n'for r in rows))
    def test_missing_evaluate_token(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d,patch.object(guard,'HERE',Path(d)),patch.object(guard,'permit'):
            with self.assertRaises(PermissionError):guard.require()
    def test_correct_frozen_token_and_barrier(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d,patch.object(guard,'HERE',Path(d)),patch.object(guard,'permit'),patch.object(guard,'checksum',return_value=guard.SEAL):
            self.environment(Path(d));self.assertEqual(guard.require()['stage'],'evaluate')
    def test_no_automatic_all_stage(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d,patch.object(guard,'HERE',Path(d)),patch.object(guard,'permit'):
            self.environment(Path(d),stage='all')
            with self.assertRaises(PermissionError):guard.require()
    def test_changed_seal_denied(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d,patch.object(guard,'HERE',Path(d)),patch.object(guard,'permit'),patch.object(guard,'checksum',return_value='bad'):
            self.environment(Path(d))
            with self.assertRaises(PermissionError):guard.require()
    def test_prepare_barrier_rechecked(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent)as d,patch.object(guard,'HERE',Path(d)),patch.object(guard,'permit'),patch.object(guard,'checksum',return_value=guard.SEAL):
            self.environment(Path(d),admitted=False)
            with self.assertRaises(PermissionError):guard.require()
    def test_public_registered_aliases(self):
        rr,models=integration.IntegrationTests().fixture();records=block(rr,rr,models,'E2016','2016',True,True)
        public=canonical(records);self.assertEqual(len(public),288)
        raw=next(r['values']for r in records if r['key'][3]=='contrast')
        row=next(r for r in public if r['kind']=='contrast')
        self.assertEqual(Q(row['D']),Q(row['m17']))
        self.assertEqual(Q(row['J_cov']),Q(row['J']))
        self.assertGreaterEqual(Q(row['up_harm_lo']),0)
        for r in public:
            if r['kind']in ('loss','source_reference'):self.assertNotIn('mse_mu',r)

if __name__=='__main__':unittest.main()
