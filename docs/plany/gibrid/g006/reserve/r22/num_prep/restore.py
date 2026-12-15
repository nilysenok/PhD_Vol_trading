"""Candidate proof-reconstruction interface, synthetic only; signed exact inputs."""
from pathlib import Path
import sys,json
from safeio import canonical,sha,verify
HERE=Path(__file__).resolve().parent
NUM=HERE.parent/'num'
EXPECTED_NUM='333863a81b672d481972e9daba853b732b73cd3e006d38d5261d0c154789d886'

def check_num():
    lock=json.loads(verify(NUM/'CODE_FREEZE_02.json',EXPECTED_NUM,NUM))
    for name,digest in lock['files'].items():
        assert Path(name).name==name and name.endswith('.py')
        verify(NUM/name,digest,NUM)
    for name,digest in lock['own_parent_dependencies'].items():
        assert name in ('fast/real.py','fast/model.py','fast/_fraction_policy.py','projection.py','s_digest.py')
        verify(NUM.parent/name,digest,NUM.parent)
    return EXPECTED_NUM

def recipe(B,X,mu,names,precision,proof,day_key):
    assert day_key[0]=='SYNTHETIC'
    row={'version':1,'kind':'R22_NUM_EXACT_RECONSTRUCTION_CANDIDATE',
         'day_key':day_key,'num_code_sha256':EXPECTED_NUM,'precision':precision,
         'names':list(names),'B':[v.hex() for v in B],'X':[v.hex() for v in X],
         'mu':[v.hex() for v in mu],'proof_sha256':sha(canonical(proof))}
    return {'recipe':row,'recipe_sha256':sha(canonical(row))}

def restore(signed):
    check_num()
    r=signed['recipe'];assert sha(canonical(r))==signed['recipe_sha256']
    assert r['num_code_sha256']==EXPECTED_NUM and r['day_key'][0]=='SYNTHETIC'
    assert r['version']==1 and r['precision'] in (96,192,384,768)
    sys.path.insert(0,str(NUM))
    from certificates import witness
    from archive import NAMES
    assert r['names']==list(NAMES)
    vectors=[]
    for name in ('B','X','mu'):
        v=[float.fromhex(x) for x in r[name]]
        assert len(v)==17 and [x.hex() for x in v]==r[name]
        vectors.append(v)
    proof,_=witness(*vectors,r['names'],r['precision'])
    assert sha(canonical(proof))==r['proof_sha256'],'reconstructed proof differs'
    return proof
