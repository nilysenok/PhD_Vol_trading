"""Freeze only own code and registered documents; no historical inputs."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
DOCS=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    output=HERE/'CODE_FREEZE_02.json'
    assert not output.exists()
    spec=DOCS/'checks/r22/NUM_EXPORT_SPEC.md'
    assert sha(spec)=='fa35e4fc24eddaaaab2437307ba996e8377f882103c87dc7a484c0cce03707d0'
    own={p.name:sha(p) for p in sorted(HERE.glob('*.py'))}
    dependencies=['fast/real.py','fast/model.py','fast/_fraction_policy.py','projection.py','s_digest.py']
    assert all(len(p.read_text().splitlines())<=250 for p in HERE.glob('*.py'))
    result={'stage':'SYNTHETIC_ONLY','E_opened':0,'history_opened':0,
            'files':own,'own_parent_dependencies':{n:sha(ROOT/n) for n in dependencies},
            'registered_documents':{'R22_NUM.md':sha(DOCS/'reserve/R22_NUM.md'),
                                    'NUM_EXPORT_SPEC.md':sha(spec)},
            'historical_export_guard':'branch SYNTHETIC only; no source reader'}
    output.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(sha(output))
if __name__=='__main__':run()
