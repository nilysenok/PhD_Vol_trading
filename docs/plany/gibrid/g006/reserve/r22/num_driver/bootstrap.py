"""Own frozen modules and metadata. No source opening at import time."""
from pathlib import Path
import hashlib,json,sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent;NUM=ROOT/'num';PREP=ROOT/'num_prep';HISTORY=ROOT/'history';OPT=HISTORY/'optimized'
sys.path[:0]=[str(NUM),str(OPT),str(HISTORY),str(ROOT/'fast'),str(ROOT),str(PREP)]
from numeric import canonical,digest
from safeio import verify,hexsha,read

def own_dependencies():
    groups={PREP:['safeio.py'],ROOT/'num':['numeric.py','models.py','certificates.py','rank.py','archive.py'],
      OPT:['history_flow_opt.py','fit_cache_top.py','choices_cached.py','prefix_cache.py','projection_cached.py'],
      HISTORY:['adapter.py','history_sink.py'], ROOT/'fast':['real.py','model.py','_fraction_policy.py'],
      ROOT:['projection.py','s_digest.py','protocol.py']}
    return {str((folder/n).relative_to(ROOT)):hashlib.sha256(read(folder/n,ROOT)).hexdigest()
            for folder,names in groups.items() for n in names}

def prep_metadata():
    p=PREP/'FINAL_CODE_INPUT_LOCK.json'
    lock=json.loads(verify(p,'ad41da312019418597d8d1050690dfd7a6030d7b30514c6638e11a19ee912321',PREP))
    objects=verify(PREP/'OWN_OBJECTS_01/objects.jsonl.gz',lock['old_input_objects_sha256'],PREP)
    streams=verify(PREP/'OWN_OBJECTS_01/streams.jsonl.gz',lock['old_streams_sha256'],PREP)
    return lock,objects,streams

def verify_code(path,expected):
    assert Path(path).parent==HERE and Path(path).name.startswith('CODE_')
    raw=read(Path(path),HERE);assert hashlib.sha256(raw).hexdigest()==expected
    lock=json.loads(raw)
    for name,value in lock['code'].items():
        assert Path(name).name==name
        verify(HERE/name,value,HERE)
    for name,value in lock['dependencies'].items():
        assert name in own_dependencies()
        verify(ROOT/name,value,ROOT)
    return lock
