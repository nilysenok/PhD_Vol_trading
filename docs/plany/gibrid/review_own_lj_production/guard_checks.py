"""Independent isolated negative semantic cases, no source imports or values."""
from copy import deepcopy
from pathlib import Path
import json
from unittest.mock import patch


def main():
    from models_v2.gl3v.gibrid import own_lj_prod_gate as gate
    original=gate.load
    names=('FINAL_READ_AUTH.json','QUALIFICATION.json','HYBRID_COMPATIBILITY.json')
    base={name:original(name) for name in names}
    assert base['FINAL_READ_AUTH.json']['read_allowed'] is False
    assert base['QUALIFICATION.json']['candidate'] is None
    assert base['QUALIFICATION.json']['qualified_6_of_6'] is False
    cases=[]
    for kind in ('composition_pending','candidate_none','qualification_false','auth_false'):
        data=deepcopy(base)
        if kind!='composition_pending':
            data['HYBRID_COMPATIBILITY.json'].update(status='PASS',final_read_allowed=True)
        if kind in ('qualification_false','auth_false'):
            data['QUALIFICATION.json']['candidate']='synthetic-metadata-only'
        if kind=='auth_false':data['QUALIFICATION.json']['qualified_6_of_6']=True
        def load(name):return data[name] if name in data else original(name)
        with patch.object(gate,'load',side_effect=load),patch.object(gate.importlib,'import_module',side_effect=AssertionError('Dynamic source import before semantic approval')):
            try:gate.run_registered()
            except ValueError as exc:
                message=str(exc)
                if kind=='composition_pending':assert 'composition' in message
                elif kind=='auth_false':assert 'locked' in message
                else:assert 'qualified' in message
            else:raise AssertionError(kind+' did not stop')
        cases.append(kind)
    from models_v2.gl3v.gibrid.own_lj_prod_metadata import source_admission,metadata_hashes
    from tempfile import TemporaryDirectory
    scope='SYNTHETIC_CONTRACT_ONLY'
    req=dict(scope=scope,range=dict(axis='origin_date',start='2014-01-01',end='2025-12-31'))
    item=dict(required_scope=scope,required_range=req['range'])
    admission=dict(admission_scope='OWN_LJ_FINAL_SOURCE_ADMISSION',source='raw_S01',admission_passed=True,
                   admitted_scope=scope,admitted_range=req['range'])
    source_admission('raw_S01',item,req,admission)  # Only metadata algebra, not an actual admission.
    for kind in ('dev_scope','short_range','missing_range','wrong_axis'):
        bad=deepcopy(admission)
        if kind=='dev_scope':bad['admission_scope']='DEV2016_2018_SOURCE_ONLY'
        elif kind=='short_range':bad['admitted_range']['end']='2018-12-29'
        elif kind=='missing_range':bad['admitted_range']=None
        else:bad['admitted_range']['axis']='another_axis'
        try:source_admission('raw_S01',item,req,bad)
        except ValueError:pass
        else:raise AssertionError(kind+' was accepted as a final source')
    with TemporaryDirectory() as name:
        folder=Path(name)
        for config in ('QUALIFICATION.json','SOURCE_ALLOWLIST.json','HYBRID_COMPATIBILITY.json','FINAL_READ_AUTH.json'):
            (folder/config).write_text('{}')
        first=metadata_hashes(folder)
        (folder/'SOURCE_ALLOWLIST.json').write_text('{"changed":true}')
        second=metadata_hashes(folder)
        assert first!=second and first['SOURCE_ALLOWLIST.json']!=second['SOURCE_ALLOWLIST.json']
    print('PASS: independent isolated semantic stops before source imports:',','.join(cases))
    print('PASS: DEV/short/missing/wrong-axis source rejection; metadata change detection')

if __name__=='__main__':main()
