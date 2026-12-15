"""Only newly identified synthetic records, before old output inventory."""
import unittest,tempfile,copy,os,json
from pathlib import Path
from adapter import Adapter,project
from safeio import canonical,sha,verify,read
HERE=Path(__file__).resolve().parent

def fixture():
    records=[];plan=[]
    for i,block in enumerate(('A','B')):
        cut=f'2015-0{i+1}-01';stop=f'2015-0{i+2}-01'
        row=dict(branch='SYNTHETIC',block=block,cut=cut,ticker='SYNTHETIC_NAME',ready=True,coefficient_sha256=sha(b'coefficient'+block.encode()))
        pair=[('parameters',row)];key,_=project('parameters',row)
        plan.append(dict(block=block,cut=cut,stop=stop,keys_sha256=sha(canonical([['parameters']+key])),
                         projected_stream_sha256=sha(canonical({'kind':'parameters','key':key,'record':row}))))
        records.append(pair)
    return plan,records

class Tests(unittest.TestCase):
    def test_projection_no_extra_values(self):
        p,r=fixture();row=dict(r[0][0][1],secret_outcome='FORBIDDEN_SENTINEL')
        key,out=project('parameters',row);self.assertNotIn('secret_outcome',out)
    def test_wrong_type(self):
        p,r=fixture();r[0][0][1]['ready']=1
        with self.assertRaises(AssertionError):project(*r[0][0])
    def test_sha(self):
        p,r=fixture();r[0][0][1]['coefficient_sha256']='bad'
        with self.assertRaises(AssertionError):project(*r[0][0])
    def test_date(self):
        p,r=fixture();r[0][0][1]['cut']='not-date'
        with self.assertRaises(ValueError):project(*r[0][0])
    def test_foreign_branch(self):
        p,r=fixture();r[0][0][1]['branch']='E2016'
        with self.assertRaises(AssertionError):project(*r[0][0])
    def test_resume_exact(self):
        p,r=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/'SYNTHETIC_RESUME';a=Adapter(root,p,sha(b'code'));a.consume('A',r[0]);a.stop('synthetic interruption')
            b=Adapter(root,p,sha(b'code'));self.assertEqual(b.done,['A']);b.consume('B',r[1]);self.assertEqual(b.done,['A','B'])
            self.assertTrue((root/'CHECKPOINT_01.json').exists());self.assertTrue((root/'STOP_01.json').exists())
    def test_missing(self):
        p,r=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            a=Adapter(Path(tmp)/'SYNTHETIC_MISSING',p,sha(b'code'))
            with self.assertRaises(AssertionError):a.consume('A',[])
    def test_duplicate(self):
        p,r=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            a=Adapter(Path(tmp)/'SYNTHETIC_DUPLICATE',p,sha(b'code'))
            with self.assertRaises(AssertionError):a.consume('A',r[0]*2)
    def test_wrong_block(self):
        p,r=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            a=Adapter(Path(tmp)/'SYNTHETIC_BLOCK',p,sha(b'code'))
            with self.assertRaises(AssertionError):a.consume('B',r[1])
    def test_resume_code_changed(self):
        p,r=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/'SYNTHETIC_CHANGED';a=Adapter(root,p,sha(b'code'));a.consume('A',r[0])
            with self.assertRaises(AssertionError):Adapter(root,p,sha(b'changed'))
    def test_resume_tamper(self):
        p,r=fixture()
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/'SYNTHETIC_TAMPER';a=Adapter(root,p,sha(b'code'));a.consume('A',r[0]);(root/'A.jsonl.gz').write_bytes(b'changed')
            with self.assertRaises(AssertionError):Adapter(root,p,sha(b'code'))
    def test_valid_hex_object_substitution(self):
        p,r=fixture();r[0][0][1]['coefficient_sha256']=sha(b'changed')
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            a=Adapter(Path(tmp)/'SYNTHETIC_SUBSTITUTE',p,sha(b'code'))
            with self.assertRaises(AssertionError):a.consume('A',r[0])
    def test_stop_during_record_generation(self):
        p,r=fixture()
        def interrupted():
            yield r[0][0]
            raise RuntimeError('artificial interrupted generator')
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp)/'SYNTHETIC_INTERRUPTED';a=Adapter(root,p,sha(b'code'))
            with self.assertRaises(RuntimeError):a.consume('A',interrupted())
            a.stop('synthetic generator stopped before write')
            b=Adapter(root,p,sha(b'code'));self.assertEqual(b.done,[]);b.consume('A',r[0])
    def test_safe_path(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp);p=root/'good';p.write_bytes(b'good');verify(p,sha(b'good'),root)
            link=root/'link';link.symlink_to(p)
            with self.assertRaises(AssertionError):read(link,root)
    def test_hardlink(self):
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            root=Path(tmp);p=root/'good';p.write_bytes(b'good');os.link(p,root/'other')
            with self.assertRaises(AssertionError):read(p,root)
if __name__=='__main__':unittest.main(verbosity=2)
