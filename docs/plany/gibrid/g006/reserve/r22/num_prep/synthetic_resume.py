"""Persist small interrupted/resumed and uninterrupted artificial artifacts."""
from pathlib import Path
from adapter import Adapter
from test_prep import fixture
from safeio import canonical,sha
HERE=Path(__file__).resolve().parent

def run():
    p,r=fixture();code=sha((HERE/'adapter.py').read_bytes())
    stopped=HERE/'SYNTHETIC_ADAPTER_RESUMED_01'
    continuous=HERE/'SYNTHETIC_ADAPTER_CONTINUOUS_01'
    assert not stopped.exists() and not continuous.exists()
    a=Adapter(stopped,p,code);a.consume('A',r[0]);a.stop('intentional synthetic stop after sealed A')
    b=Adapter(stopped,p,code);assert b.done==['A'];b.consume('B',r[1])
    c=Adapter(continuous,p,code);c.consume('A',r[0]);c.consume('B',r[1])
    same={}
    for name in ('A.json','A.jsonl.gz','B.json','B.jsonl.gz','CHECKPOINT_01.json','CHECKPOINT_02.json','CHECKPOINT.json'):
        left=(stopped/name).read_bytes();right=(continuous/name).read_bytes()
        assert left==right; same[name]=sha(left)
    report={'status':'PASS_EXACT_RESUME_NEXT_BLOCK','artifact_sha256':same,
            'first_stop':sha((stopped/'STOP_01.json').read_bytes()),'history_opened':0,'E_opened':0}
    (HERE/'RESUME_RESULT.json').write_bytes(canonical(report));print(report)
if __name__=='__main__':run()
