"""Synthetic admission/manifests/typed-source checks; no historical source data."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile,json,datetime as dt,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid import input837 as unit

def main():
    with tempfile.TemporaryDirectory() as temporary:
        repo=Path(temporary);root=repo/'docs/plany/gibrid';public=root/'source/public';public.mkdir(parents=True)
        for name in ('kartochki/K840_krug837.md','prospective_837/NATIVE_DRAFT.md'):
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('synthetic frozen card')
        for relative in unit.CODE_PATHS:
            path=repo/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('synthetic frozen code')
        admission=root/'admission.json'
        def committed(cmd,**kwargs):return (repo/cmd[2].removeprefix('HEAD:')).read_bytes()
        rows=[dict(series=s,vintage_date=(dt.date(2014,1,3)+dt.timedelta(days=7*k)).isoformat(),passed=True)
             for k in range(260) for s in unit.SERIES]
        (public/'manifest.json').write_text(json.dumps(rows));(public/'LINKAGE.json').write_text('{}')
        record=dict(passed=True,source_model_admission=True,predictor_admission=False,scope='DEV2016_2018_SOURCE_ONLY',
            responses=520,first_friday='2014-01-03',last_friday='2018-12-21',max_origin_date='2018-12-29',
            public_manifest_sha256=unit.sha(public/'manifest.json'),linkage_sha256=unit.sha(public/'LINKAGE.json'))
        with patch.multiple(unit,REPO=repo,ROOT=root,PUBLIC=public,ADMISSION=admission),patch.object(unit.subprocess,'check_output',committed):
            try:unit.guard()
            except RuntimeError:pass
            else:raise AssertionError('missing admission accepted')
            admission.write_text(json.dumps(record));assert unit.guard()['responses']==520
            for key,value in [('source_model_admission',False),('predictor_admission',True),('responses',519),('scope','FINAL')]:
                admission.write_text(json.dumps(record|{key:value}))
                try:unit.guard()
                except AssertionError:pass
                else:raise AssertionError(key)
            admission.write_text(json.dumps(record));(public/'LINKAGE.json').write_text('{"changed":true}')
            try:unit.guard()
            except AssertionError:pass
            else:raise AssertionError('changed linkage accepted')
    class FakeAPI:
        missing=False
        def metadata_state(self,origin,series):
            if self.missing:raise RuntimeError('IncompleteCollection synthetic')
            known=series=='NFCI';friday=origin-dt.timedelta(days=(origin.weekday()-4)%7)
            if origin-friday<dt.timedelta(days=2):friday-=dt.timedelta(days=7)
            return SimpleNamespace(origin=origin,required_friday=friday,earliest_origin=friday+dt.timedelta(days=2),
              vintage_age_days=(origin-friday).days,body_sha='a'*64,observation_date=friday-dt.timedelta(days=7),
              observation_age_days=(origin-friday).days+7,known=known,value=0.)
    api=FakeAPI();scope={'max_origin_date':'2018-12-29'}
    a=unit.source_fields(api,['2015-01-05'],scope)
    assert a['source_value'][0,0]==0 and not a['source_known'][0]
    assert np.isnan(a['q']).all() and np.isnan(a['c']).all()
    api.missing=True
    try:unit.source_fields(api,['2015-01-05'],scope)
    except RuntimeError as error:assert 'IncompleteCollection' in str(error)
    else:raise AssertionError('collection missing treated as NA')
    print('PASS fake guard exact520/scope/hash/missing; typed zero/NA/collection STOP; no real source/model read')

if __name__=='__main__':main()
