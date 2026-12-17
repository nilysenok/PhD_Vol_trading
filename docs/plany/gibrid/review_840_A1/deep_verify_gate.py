"""Root exact54 released-deep scope/hash gate before any scientific decoder."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

R=Path(__file__).resolve().parents[4]
D=R/'docs/plany/gibrid'
V=D/'review_840_A1'
P=D/'deep_840_A1/diagnostics_recovery1'
RECEIPT_SHA='81c89c54d2440f9e65b7c8e8431e20db7ca0d0ad06e97683a4268c01eb059301'
CODE=('deep_verify_gate.py','deep_verify_losses.py','deep_verify_science.py','deep_verify_run.py','deep_verify_registry.py')


def digest(path):
    value=sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def frozen(path):
    assert subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(R))],cwd=R)==path.read_bytes()


def gate():
    for name in CODE:frozen(V/name)
    frozen(P/'DEEP_RECEIPT.json');frozen(P/'RUN_INTENT.json')
    assert digest(P/'DEEP_RECEIPT.json')==RECEIPT_SHA
    receipt=json.loads((P/'DEEP_RECEIPT.json').read_text())
    from docs.plany.gibrid.deep_840_A1_stable_math.guard import preflight
    evidence,heads,processes,references,native,exposure=preflight(__file__)
    assert receipt['evidence']==evidence and receipt['scope']=='A1_FIXED_DEEP_DIAGNOSTICS_ONLY'
    assert json.loads((P/'RUN_INTENT.json').read_text())==evidence
    expected={f'{tag}_{b}_{h}' for tag,year in (('full',2016),('T2019',2018))
        for b in [f'{y}Q{q}' for y in range(2015,year) for q in (1,2,3,4)]+[str(year)] for h in (1,5,22)}
    assert set(receipt['keys'])==expected and len(receipt['keys'])==receipt['files']==54
    assert set(heads)==set(processes)==set(references)==set(exposure)==expected
    assert all(receipt[k]==0 for k in ('fits','new_forecasts','additional_quality_candidates','significance_computed','final_panels_read'))
    assert receipt['source_model_admission'] is False and receipt['final_admission'] is False
    outputs=receipt['outputs_sha256']
    assert set(outputs)=={k+'.json' for k in expected}|{'summary.json'}
    assert {p.name for p in P.iterdir()}==set(outputs)|{'RUN_INTENT.json','DEEP_RECEIPT.json'}
    for name,value in outputs.items():assert digest(P/name)==value
    return receipt,heads,processes,{r['key']:r for r in native['records']},exposure
