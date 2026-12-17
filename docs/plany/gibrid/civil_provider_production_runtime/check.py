"""Pure check and code-only dependency fingerprint; never opens source payloads."""
from pathlib import Path
from hashlib import sha256
import json
HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]

def bindings():
    own=list(HERE.glob('*.py'))
    engine=HERE.parent/'source_closed_forward_origin/civil_provider'
    sealed=[engine/name for name in ('engine_provider.py','engine_teachers.py','engine_ledger.py')]
    lock=HERE.parent/'own_lj_production/SOURCE_CODE_LOCK.json'
    for row in json.loads(lock.read_text()):
        if Path(row['path']).suffix=='.py':
            p=REPO/row['path']
            if sha256(p.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('sealed own-LJ code changed: '+row['path'])
            sealed.append(p)
    files=sorted(set(own+sealed+[lock,HERE.parent/'civil_provider_production/calendar.py']))
    return {str(p.relative_to(REPO)):sha256(p.read_bytes()).hexdigest() for p in files}

def main():
    from .pure import main as pure
    pure();files=bindings()
    result=dict(passed=True,pure_only=True,actual_final_raw_reads=0,actual_forecast_reads=0,actual_Y_reads=0,
        source_admission=False,final_admission=False,code_sha256=files,
        code_digest=sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
    (HERE/'PREPARATION.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: new concrete dated router; sealed dependency source bytes unchanged')
if __name__=='__main__':main()
