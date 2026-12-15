"""Synthetic PREP faults and resume. Output is never deleted."""
from pathlib import Path
import argparse
import copy
import gzip
import json
import unittest
from unittest.mock import patch
from adapter import Store,Stop,KINDS,digest,record_key,canonical
from artificial import make

PARENT=None


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks,cls.pin=make()

    def store(self,suffix=''):
        return Store(PARENT/(self._testMethodName+suffix),copy.deepcopy(self.pin))

    def test_roundtrip_all_fields_shared_A(self):
        store=self.store();result=store.run(self.blocks)
        self.assertEqual(result['unique_objects'],2)
        seen=set();count=0
        for i,payload in enumerate(self.blocks):
            for kind in KINDS:
                expected=[]
                for row in payload[kind]:
                    key=tuple(record_key(kind,row))
                    if key not in seen:
                        expected.append(row);seen.add(key)
                p=store.path/f'BLOCK_{i:02d}_{kind}.jsonl.gz'
                with gzip.open(p,'rt') as stream:
                    actual=[store.decode(kind,json.loads(line)) for line in stream]
                self.assertEqual(canonical(actual),canonical(expected));count+=len(actual)
        self.assertGreater(count,200)

    def test_stop_then_resume_exact_next_block(self):
        full=self.store('_baseline');full.run(self.blocks)
        interrupted=self.store('_resume')
        with self.assertRaises(Stop):
            interrupted.run(self.blocks,stop_after=1)
        resumed=Store(interrupted.path,self.pin)
        self.assertEqual(resumed.completed,2)
        resumed.run(self.blocks)
        self.assertTrue((resumed.path/'STOP_INITIAL.txt').exists())
        for p in full.path.glob('BLOCK_*.gz'):
            self.assertEqual(p.read_bytes(),(resumed.path/p.name).read_bytes())

    def test_substitute_object_and_missing_key(self):
        for field in ['models','daily']:
            store=self.store('_'+field)
            bad=copy.deepcopy(self.blocks);bad[0][field]=bad[0][field][1:]
            with self.assertRaises(Stop):
                store.run(bad)
            self.assertTrue((store.path/'STOP_INITIAL.txt').exists())

    def test_duplicate_key_even_with_new_pin(self):
        bad=copy.deepcopy(self.blocks)
        bad[1]['certificates'].append(copy.deepcopy(bad[1]['certificates'][0]))
        pin=copy.deepcopy(self.pin);pin['blocks'][1]['sha256']=digest(bad[1])
        store=Store(PARENT/self._testMethodName,pin)
        with self.assertRaises(Stop):
            store.run(bad)

    def test_date_and_type_rejected(self):
        for value in [123,'2015-99-99','2014-12-31']:
            row=copy.deepcopy(self.blocks[0]['daily'][0]);row['s']=value
            with self.assertRaises(Stop):
                record_key('daily',row)
        row=copy.deepcopy(self.blocks[1]['certificates'][0]);row['policy']='UNKNOWN'
        with self.assertRaises(Stop):
            record_key('certificates',row)

    def test_changed_resume_pin(self):
        store=self.store()
        with self.assertRaises(Stop):
            store.run(self.blocks,stop_after=0)
        bad=copy.deepcopy(self.pin);bad['blocks'][1]['sha256']='0'*64
        with self.assertRaises(Stop):
            Store(store.path,bad)

    def test_corrupted_checkpoint_stream(self):
        store=self.store()
        with self.assertRaises(Stop):
            store.run(self.blocks,stop_after=0)
        p=store.path/'BLOCK_00_daily.jsonl.gz'
        original=p.read_bytes()
        (store.path/'ORIGINAL_DAILY.gz').write_bytes(original)
        p.write_bytes(original+b'corrupted synthetic test')
        with self.assertRaises(Stop):
            Store(store.path,self.pin)

    def test_corrupted_A_witness(self):
        store=self.store();store.run(self.blocks)
        p=next((store.path/'objects').glob('*.json.gz'))
        original=p.read_bytes();(store.path/'ORIGINAL_PROOF.json.gz').write_bytes(original)
        with gzip.open(p,'rt') as stream:
            payload=json.load(stream)
        payload['A_sha256']='0'*64
        with gzip.open(p,'wb') as stream:
            stream.write(canonical(payload))
        with self.assertRaises(Stop):
            Store(store.path,self.pin)

    def test_disk_gate_before_output_block(self):
        store=self.store()
        with patch('adapter.shutil.disk_usage',return_value=type('Disk',(),{'free':0})()):
            with self.assertRaises(Stop):
                store.run(self.blocks)
        self.assertFalse(any(store.path.glob('BLOCK_*.gz')))

    def test_partial_block_is_preserved_and_refused(self):
        store=self.store()
        p=store.path/'BLOCK_00_daily.jsonl.gz';p.write_bytes(b'partial artificial bytes')
        with self.assertRaises(Stop):
            Store(store.path,self.pin)
        self.assertEqual(p.read_bytes(),b'partial artificial bytes')

    def test_checkpoint_signature_corruption(self):
        store=self.store()
        with self.assertRaises(Stop):
            store.run(self.blocks,stop_after=0)
        p=store.path/'CHECKPOINT_00.json';original=p.read_bytes()
        (store.path/'ORIGINAL_CHECKPOINT.json').write_bytes(original)
        p.write_bytes(original+b' ')
        with self.assertRaises(Stop):
            Store(store.path,self.pin)

    def test_old_observer_field_semantics(self):
        from old_interface import observation,NAMES
        daily=self.blocks[1]['daily'][0]
        old=[]
        for i,name in enumerate(NAMES):
            row={k:daily[k] for k in ['branch','block','s','ready_D','ready_U','ready_S']}
            row.update(ticker=name,source_cut=daily['cut'],B=daily['B'][i],X=daily['X'][i],
                mu_old=daily['mu_saved'][i],pi={p:v[i] for p,v in daily['pi_saved'].items()})
            old.append(row)
        self.assertEqual(observation(old,daily,'2015-04-01','2015-07-01')['status'],'PASS_OBSERVER_STRUCTURE')
        bad=copy.deepcopy(old);bad[0]['source_cut']='2015-04-03'
        with self.assertRaises(Stop):
            observation(bad,daily,'2015-04-01','2015-07-01')

    def test_old_hash_reproduction_no_new_hash_substitute(self):
        from old_interface import certificate,legacy_certificate_sha
        context=dict(branch='E2016',block='2015Q2',s='2015-04-04',policy='D')
        obj=dict(pi=[.5]*17,rank=5,dps=96)
        key=tuple(context[k] for k in ['branch','block','s','policy'])
        registry={key:legacy_certificate_sha(obj)}
        old=dict(s=context['s'],policy='D',sha256=registry[key])
        self.assertEqual(certificate(context,old,obj,registry)['status'],'OLD_CERTIFICATE_REPRODUCED')
        with self.assertRaises(Stop):
            certificate(context,old,dict(obj,rank=4),registry)
        with self.assertRaises(Stop):
            certificate(context,old,obj,{})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',required=True)
    args=parser.parse_args();PARENT=Path(args.out).resolve()
    if Path(__file__).resolve().parent not in PARENT.parents:
        raise Stop('local synthetic unit output only')
    PARENT.mkdir()
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    raise SystemExit(0 if result.wasSuccessful() else 1)
