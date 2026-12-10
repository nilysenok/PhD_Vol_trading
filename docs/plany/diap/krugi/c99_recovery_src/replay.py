"""Run from repo root. Reproduce known C99 S6; no registry/gate writes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

OLD = '/private/tmp/claude-501/-Users-nilysenok-Developer-PhD-Vol-trading/bcbcbb6a-5908-40eb-b928-af0640c5550b/scratchpad'
root = Path.cwd()
source = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--out', required=True)
args = parser.parse_args()
out = Path(args.out).resolve()
assert not out.exists(), 'Choose a new directory: prevent duplicate journal rows'
(out / 'c111s_S6').mkdir(parents=True)
(out / 'c85s_S6').mkdir()
inputs = {}
for f in (source / 'original_S6').glob('*.py'):
    content = f.read_text()
    inputs[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
    (out / 'c111s_S6' / f.name).write_text(content.replace(OLD,str(out)))
(out / 'build_market.py').write_text((source / 'build_market.py').read_text())

def run(script):
    with (script.parent / (script.stem + '.log')).open('w') as log:
        subprocess.run([sys.executable,str(script)],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=540)

run(out / 'build_market.py')
for name in ['s1','s2','s3','s4','csv']:
    run(out / 'c111s_S6' / ('c111s6_' + name + '.py'))
(out / 'source_sha256.json').write_text(json.dumps(inputs,indent=2,sort_keys=True))
print(out / 'c111s_S6/prosmotry_c99_S6.csv')
