"""Execute independent fake CHECK; preserve before/after fingerprints and evidence."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from datetime import datetime,timezone
import traceback

ROOT=Path(__file__).resolve().parents[4]
STRUCTURAL=ROOT/'docs/plany/diap/state/c108_independent_proof_structural.json'
STRUCTURAL_SHA='2b0a02e4f3e3dde1a04b48832c3904e4c9f5db8f258e7b92288d6339116158cf'


def fingerprint():
    from c108_proof import fingerprint as combined
    result=combined()
    if hashlib.sha256(STRUCTURAL.read_bytes()).hexdigest()!=STRUCTURAL_SHA:
        raise ValueError('immutable structural proof changed')
    result['structural_proof_sha256']=STRUCTURAL_SHA
    frozen=[*ROOT.glob('docs/plany/diap/krugi/c107_*.py'),ROOT/'tests/diap/test_c107_research.py']
    result['frozen_c107_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen}
    return result


def produce(path):
    path=Path(path)
    if path.exists():
        raise FileExistsError('Refuse replacing immutable synthetic proof')
    before=fingerprint();started=datetime.now(timezone.utc).isoformat()
    command=['python3','-m','pytest','tests/diap/test_c108_research.py','-q']
    proof=dict(status='ERROR',scope='experimental_synthetic_only',structural_admissibility='NO_GO',
        real_history_permission=False,historical_callbacks=0,command=command,started=started,before=before)
    try:
        with tempfile.TemporaryDirectory(prefix='c108_proof_') as temporary:
            report=Path(temporary)/'activation.json'
            env=dict(os.environ,C108_SYNTHETIC_PROOF_RESULT=str(report))
            completed=subprocess.run(command,cwd=ROOT,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
            proof.update(returncode=completed.returncode,output=completed.stdout,
                output_sha256=hashlib.sha256(completed.stdout.encode()).hexdigest(),after=fingerprint())
            if report.exists():
                proof['activation']=json.loads(report.read_text())
            proof['status']='PASS' if completed.returncode==0 and proof['after']==before and 'activation' in proof else 'FAIL'
    except BaseException as error:
        proof.update(error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('x') as stream:
            json.dump(proof,stream,ensure_ascii=False,sort_keys=True,separators=(',',':'),default=str)
            stream.write('\n');stream.flush();os.fsync(stream.fileno())
    if proof['status']!='PASS':
        raise ValueError('C108 synthetic CHECK failed/source changed/activation absent')
    return proof
