"""Only artificial source/metadata faults; never request historical execution."""
from pathlib import Path
from datetime import date
import argparse
import copy
import gzip
import json
import unittest
from unittest.mock import patch
from bootstrap import HERE,Stop,verify_prior,sha

verify_prior()
from temporal import ArtificialSource,build_prefix,canonical
from sink import DiskGuard,RESERVE
from registry import Registry
from observer import converted
import resume
import run

OUT=None


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prefix=OUT/'ARTIFICIAL_PREFIX.jsonl.gz'
        cls.prefix_sha=build_prefix(cls.prefix)

    def case(self):
        p=OUT/self._testMethodName;p.mkdir();return p

    def test_strict_prefix_before_value_access(self):
        source=ArtificialSource(self.prefix,self.prefix_sha)
        class Poison:
            def __getitem__(self,key):
                raise AssertionError('future data accessed')
        source.data=Poison()
        for day,query,stop in [(date(2015,1,1),date(2015,1,1),date(2015,4,1)),
                              (date(2015,1,1),date(2015,1,2),date(2015,1,1))]:
            with self.assertRaises(Stop):
                source.values(day,query,stop)

    def test_non_session_still_has_receipt(self):
        source=ArtificialSource(self.prefix,self.prefix_sha)
        self.assertEqual(source.values(date(2015,1,3),date(2015,1,4),date(2015,4,1)),{})
        self.assertEqual(len(source.receipts),1)

    def test_prefix_SHA_substitution(self):
        p=self.case()/'changed.gz';p.write_bytes(self.prefix.read_bytes()+b'changed')
        with self.assertRaises(Stop):
            ArtificialSource(p,self.prefix_sha)

    def test_missing_extra_duplicate_input_keys(self):
        root=self.case()
        with gzip.open(self.prefix,'rt') as stream:
            raw=[json.loads(line) for line in stream]
        variants=[raw[1:],raw+[raw[-1]],copy.deepcopy(raw)]
        variants[2][0]['values']['UNKNOWN']='0x1.0000000000000p+0'
        for i,values in enumerate(variants):
            p=root/f'mutant{i}.gz'
            with gzip.open(p,'wb') as stream:
                for row in values:
                    stream.write(canonical(row))
            with self.assertRaises(Stop):
                ArtificialSource(p,sha(p))

    def test_old_SHA_and_extra_key(self):
        key=('E2016','2015Q1','2015-01-01','D')
        registry=Registry([dict(kind='certificate',key=list(key),old_sha256='1'*64)],self.case(),
                          ['E2016'],[('E2016','2015Q1')])
        with self.assertRaises(Stop):
            registry.certificate(key,'2'*64)
        with self.assertRaises(Stop):
            registry.certificate(('E2016','2015Q1','2015-01-02','D'),'1'*64)

    def test_future_row_rejected_before_NUM_fit(self):
        row=dict(block_cut=date(2015,1,1),block_stop=date(2015,4,1),s=date(2015,1,1),
            v=date(2015,2,1),received=date(2015,2,2),target_idx=23,Y=.25,
            B=.25,X=.5,mu_old=.25,errors=(),market_expr=None)
        bounds={'2015Q1':('2015-01-01','2015-04-01')}
        self.assertEqual(converted(row,'AFLT','E2016',bounds,date(2015,4,1))['target_idx'],23)
        bad=dict(row,received=date(2015,4,2))
        with self.assertRaises(Stop):
            converted(bad,'AFLT','E2016',bounds,date(2015,4,1))

    def test_two_GiB_reserve_inside_write(self):
        guard=DiskGuard(self.case())
        fake=type('Disk',(),{'free':RESERVE+100})()
        with patch('sink.shutil.disk_usage',return_value=fake):
            self.assertEqual(guard.check(100),RESERVE+100)
            with self.assertRaises(Stop):
                guard.check(101)

    def sealed(self,root,code='unit-code',block='2015Q1'):
        (root/'COMMAND.json').write_text(json.dumps(dict(code_id=code)))
        p=root/'numeric/E2016'/block;p.mkdir(parents=True)
        files={}
        for kind in ['models','training','daily','certificates','geometry','provenance']:
            f=p/(kind+'.jsonl.gz');f.write_bytes(b'artificial placeholder')
            files[f.name]=sha(f)
        (p/'manifest.json').write_text(json.dumps(dict(driver_id=code,branch='E2016',block=block,files=files)))
        return p

    def test_code_change_at_resume_and_missing_stream(self):
        root=self.case();p=self.sealed(root)
        self.assertEqual(len(resume.load(root,'unit-code')),1)
        with self.assertRaises(Stop):
            resume.load(root,'other-code')
        value=json.loads((p/'manifest.json').read_text());value['files'].pop('daily.jsonl.gz')
        (p/'ORIGINAL_MANIFEST.json').write_bytes((p/'manifest.json').read_bytes())
        (p/'manifest.json').write_text(json.dumps(value))
        with self.assertRaises(Stop):
            resume.load(root,'unit-code')

    def test_resume_gap_or_unregistered_boundary(self):
        root=self.case();self.sealed(root,block='2015Q2')
        with self.assertRaises(Stop):
            resume.load(root,'unit-code')
        with self.assertRaises(Stop):
            resume.load(root,'unit-code','E2016:UNKNOWN')

    def test_historical_gate_precedes_loader(self):
        import history_source
        out=self.case()/'forbidden_history'
        with patch.object(history_source,'verified_load',side_effect=AssertionError('real loader called')) as loader:
            with self.assertRaises(Stop):
                run.run('historical',out,'0'*64)
            loader.assert_not_called()
        self.assertFalse(out.exists())

    def test_coarse_cache_is_private_and_precision_keyed(self):
        import assemble
        counter=[];first={};second={}
        build=lambda:counter.append(1) or object()
        a=assemble.cached(first,('cut','AFLT',96,'coarse'),build)
        self.assertIs(a,assemble.cached(first,('cut','AFLT',96,'coarse'),build))
        self.assertIsNot(a,assemble.cached(first,('cut','AFLT',192,'coarse'),build))
        self.assertIsNot(a,assemble.cached(second,('cut','AFLT',96,'coarse'),build))
        self.assertEqual(len(counter),3)

    def test_partial_legacy_handles_always_close(self):
        from sink import close_legacy_partial
        root=self.case();p=root/'partial.gz';raw=p.open('xb')
        gz=gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0)
        gz.write(b'artificial partial stream')
        engine=type('Engine',(),{'output':type('Output',(),{'handles':{'x':(raw,gz)}})()})()
        self.assertEqual(close_legacy_partial(engine),[])
        self.assertTrue(raw.closed and gz.closed)
        with gzip.open(p,'rb') as stream:
            self.assertEqual(stream.read(),b'artificial partial stream')

    def test_source_helper_change_precedes_loader(self):
        import bootstrap
        original=bootstrap.sha
        def changed(path):
            if str(path).endswith('checks/r22p/audit.py'):
                return '0'*64
            return original(path)
        with patch.object(bootstrap,'sha',changed):
            with self.assertRaises(Stop):
                bootstrap.verify_prior()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    args=parser.parse_args();OUT=Path(args.out).resolve()
    if HERE not in OUT.parents:
        raise Stop('own artificial driver tests only')
    OUT.mkdir()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    raise SystemExit(0 if result.wasSuccessful() else 1)
