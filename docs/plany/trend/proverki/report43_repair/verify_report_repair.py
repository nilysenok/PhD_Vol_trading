"""Read-only report repair verifier. No scientific imports or computations."""
import argparse,ast,hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=argparse.ArgumentParser();p.add_argument('--after',action='store_true');a=p.parse_args()
m=json.loads((BASE/'REPAIR_PROOF.json').read_text())
old=(BASE/'initial_in_memory.md').read_text();new=(BASE/'expected_saved_renderer.md').read_text()
assert sha(BASE/'initial_in_memory.md')==m['before_sha256']
assert sha(BASE/'expected_saved_renderer.md')==m['after_sha256']
assert sha(BASE/'report43.applypatch')==m['report_patch_sha256']
assert sha('/tmp/trend_transfer43/MANIFEST.json')==m['original_transfer_manifest_sha256']
before=old.splitlines(True);after=new.splitlines(True);assert len(before)==len(after)
changed=0
for x,y in zip(before,after):
    if x==y:continue
    assert x.startswith('Reference43 provenance: ') and y.startswith('Reference43 provenance: ')
    assert ast.literal_eval(x.split(': ',1)[1])==ast.literal_eval(y.split(': ',1)[1])
    changed+=1
assert changed==8
assert sha(m['target'])==m['after_sha256' if a.after else 'before_sha256']
for path,h in m['preserved'].items():assert sha(path)==h,path
print(json.dumps({'status':'REPORT43 '+('AFTER' if a.after else 'BEFORE')+' EXACT','provenance_lines_changed':8,'semantic_values_equal':True,'all_other_report_bytes_equal':True,'protected_files_exact':len(m['preserved']),'new_models_or_market_reads':0},indent=2))
