"""Validate the new metadata registry only, without revisiting S streams."""
from pathlib import Path
from datetime import date
import gzip
import hashlib
import json
import re

HERE=Path(__file__).resolve().parent
root=HERE/'own_inventory1'
freeze=json.loads((root/'FREEZE.json').read_text())
allowed={'RULES_SHA.txt','SUMMARY.json','OBJECTS.jsonl.gz','A_BINDINGS.jsonl.gz'}
assert set(freeze['files'])==allowed
for name,value in freeze['files'].items():
    assert hashlib.sha256((root/name).read_bytes()).hexdigest()==value
seen=set();certificates=set();scores=set();counts={}
with gzip.open(root/'OBJECTS.jsonl.gz','rt') as stream:
    for line in stream:
        row=json.loads(line);kind=row['kind'];key=row['key']
        assert (kind,tuple(key)) not in seen
        seen.add((kind,tuple(key)));counts[kind]=counts.get(kind,0)+1
        if kind in ['old_file','certificate']:
            assert re.fullmatch('[0-9a-f]{64}',row['old_sha256'])
        else:
            assert row['old_sha256'] is None
        if kind=='old_file':
            assert len(key)==1 and not Path(key[0]).is_absolute() and '..' not in Path(key[0]).parts
        elif kind in ['certificate','score']:
            assert len(key)==4 and date.fromisoformat(key[2]).isoformat()==key[2]
            (certificates if kind=='certificate' else scores).add(tuple(key))
        elif kind=='coefficient':
            assert len(key)==6 and key[4] in ['coarse','S','M','F']
            assert key[5] is None or key[5] in ['96','192','384','768']
            assert date.fromisoformat(key[2]).isoformat()==key[2]
        else:
            raise AssertionError('unknown object type')
assert certificates==scores and len(certificates)==22132
bindings=[]
with gzip.open(root/'A_BINDINGS.jsonl.gz','rt') as stream:
    for line in stream:
        row=json.loads(line)
        assert row['status']=='NEW_BINDING_NOT_OLD_SHA'
        assert re.fullmatch('[0-9a-f]{64}',row['new_PREP_A_sha256'])
        assert type(row['active']) is int and 0<=row['active']<=17
        bindings.append(row)
summary=json.loads((root/'SUMMARY.json').read_text())
assert len(bindings)==summary['ready_dates']==2012
assert len({r['new_PREP_A_sha256'] for r in bindings})==summary['unique_A']==1146
assert len(seen)==summary['registry_rows']
print(json.dumps(dict(status='PASS_METADATA_REGISTRY_FIELDS',counts=counts,
    A_dates=len(bindings),unique_A=summary['unique_A'],history_replayed=False,E_openings=0),indent=2))
