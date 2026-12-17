"""Independent fake pair scheduling and public redaction checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from ..source_alfred_bulk_civil_probe import contract as C
from ..source_alfred_bulk_civil_probe.runner import collect
from .pure import response,denied


def run():
    with TemporaryDirectory() as tmp:
        t=Path(tmp);calls=[]
        def fake(r):
            if r['phase']=='EXTENDED':assert {C.key(x) for x in C.rows('NORMAL')}<={*calls}
            calls.append(C.key(r));return response(r,r['vintage']+',0\n')
        assert collect(t/'normal',dict(extended_metadata_diagnostic=False),fake) and len(calls)==6
        calls.clear();assert collect(t/'full',dict(extended_metadata_diagnostic=True),fake) and len(calls)==12
        assert len(set(calls))==12
        denied(lambda:collect(t/'full',dict(extended_metadata_diagnostic=True),fake))
        calls.clear()
        def bad(r):
            calls.append(C.key(r));x=response(r,r['vintage']+',0\n')
            if r['series']=='VIXCLS':x['final_url']='https://evil.invalid/DUMMY_PATH?secret=DUMMY_TOKEN'
            return x
        assert collect(t/'bad',dict(extended_metadata_diagnostic=True),bad) is False
        assert len(calls)==2 and len(list((t/'bad/results').glob('*.json')))==2
        for p in (t/'bad/results').glob('*.json'):
            text=p.read_text();assert 'DUMMY_TOKEN' not in text and 'DUMMY_PATH' not in text
        assert any('DUMMY_TOKEN' in p.read_text() for p in (t/'bad/local_headers').glob('*.json'))
    return dict(passed=True,all_six_normal_before_optional_extended=True,
        first_reject_pair_drained_and_STOP=True,no_reentry=True,rejected_URL_private_only=True,network_calls=0)
