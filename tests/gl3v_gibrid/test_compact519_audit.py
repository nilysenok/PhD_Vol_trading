"""Synthetic compact-v1 fixtures only. No project observation files are read."""
from pathlib import Path
import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

CHECKERS=Path(__file__).parents[2]/'docs/plany/gibrid/proverka'
spec=importlib.util.spec_from_file_location('compact519_audit',CHECKERS/'compact519.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)


def case(tmp_path,monkeypatch,n=519,period='full',h=1,anchor_B=False):
    monkeypatch.setattr(a,'DATA',tmp_path)
    anchor=pd.DataFrame(dict(ticker=['AFLT','AFLT','VTBR'],date=pd.to_datetime(['2019-01-02','2019-01-03','2019-01-02']),tp=pd.to_datetime(['2019-01-04','2019-01-05','2019-01-04']),rv=[.2,.3,.4],state=np.array([0,1,7],dtype=np.int64),H152_P22=[.21,.31,.41],f_harj=[.22,.32,.42],M=[1.,2.,3.],L=[.1,.2,.3],D=[0.,.1,.2],w=[.2,.3,.4],C=[1.,1.,1.],baseline_reference=[.3,.4,.5]))
    if anchor_B:anchor['B']=[9.,8.,7.]
    anchor_path=tmp_path/'krug_152'/f'H152_P22_{period}_h{h}.parquet'
    anchor_path.parent.mkdir(parents=True,exist_ok=True);anchor.to_parquet(anchor_path,index=False)
    name=f'H{n}_P5';full=anchor.copy();full['B']=[0.,.01,.02];full['x1']=[2.,3.,4.];full['new_int']=pd.Series([1,None,3],dtype='Int64');full['source_date']=pd.to_datetime(['2019-01-01',None,'2019-01-01']);full[name]=[.23,.33,.43]
    inherited=[c for c in anchor if c not in a.KEEP]
    payload=full[[c for c in full if c not in inherited]]
    path=tmp_path/f'krug_{n}'/f'{name}_{period}_h{h}.parquet'
    path.parent.mkdir(parents=True,exist_ok=True);payload.to_parquet(path,index=False)
    manifest=dict(version=1,name=name,period=period,h=h,columns=list(full.columns),inherited=inherited,anchor_sha256=a.sha256(anchor_path),parquet_sha256=a.sha256(path))
    path.with_suffix('.json').write_text(json.dumps(manifest))
    return path,anchor_path,full,manifest


def manifest_write(path,manifest):path.with_suffix('.json').write_text(json.dumps(manifest))


def payload_write(path,p,manifest):
    p.to_parquet(path,index=False);manifest['parquet_sha256']=a.sha256(path);manifest_write(path,manifest)


@pytest.mark.parametrize('period,h',[('full',1),('T2019',5),('extended',22)])
def test_full_frame_roundtrip_all_new_fields_and_projection(tmp_path,monkeypatch,period,h):
    path,_,expected,_=case(tmp_path,monkeypatch,period=period,h=h)
    pd.testing.assert_frame_equal(a.read(path),expected,check_exact=True)
    pd.testing.assert_frame_equal(a.read(path,columns=['x1','M','ticker','B']),expected[['x1','M','ticker','B']],check_exact=True)


def test_B_is_only_permitted_overlap_difference(tmp_path,monkeypatch):
    path,_,expected,_=case(tmp_path,monkeypatch,anchor_B=True)
    pd.testing.assert_frame_equal(a.read(path),expected,check_exact=True)


@pytest.mark.parametrize('field',['rv','state','H152_P22','f_harj','ticker','date','tp'])
def test_all_overlap_fields_are_exact(tmp_path,monkeypatch,field):
    path,_,_,manifest=case(tmp_path,monkeypatch)
    p=pd.read_parquet(path)
    if field in ('date','tp'):p.loc[0,field]+=pd.Timedelta(minutes=1)
    elif field=='ticker':p.loc[0,field]='SBER'
    else:p.loc[0,field]+=1
    payload_write(path,p,manifest)
    with pytest.raises(a.CompactError,match='overlap|keys'):a.read(path)


def test_row_order_and_count_are_not_repaired(tmp_path,monkeypatch):
    path,_,_,manifest=case(tmp_path,monkeypatch);p=pd.read_parquet(path)
    payload_write(path,p.iloc[::-1].reset_index(drop=True),manifest)
    with pytest.raises(a.CompactError,match='row order'):a.read(path)
    payload_write(path,p.iloc[:2],manifest)
    with pytest.raises(a.CompactError,match='row count'):a.read(path)


@pytest.mark.parametrize('target',['anchor','parquet'])
def test_both_sha_digests_are_enforced(tmp_path,monkeypatch,target):
    path,anchor,_,_=case(tmp_path,monkeypatch)
    changed=anchor if target=='anchor' else path
    with changed.open('ab') as stream:stream.write(b'changed')
    with pytest.raises(a.CompactError,match='SHA mismatch'):a.read(path)


@pytest.mark.parametrize('field,value',[('version',2),('version',True),('name','H520_P5'),('period','extended'),('h',5),('h',True),('anchor_path','/tmp/evil.parquet')])
def test_manifest_identity_schema_and_routes(tmp_path,monkeypatch,field,value):
    path,_,_,manifest=case(tmp_path,monkeypatch);manifest[field]=value;manifest_write(path,manifest)
    with pytest.raises(a.CompactError):a.read(path)


def test_missing_manifest_duplicate_json_keys_and_bad_hash(tmp_path,monkeypatch):
    path,_,_,manifest=case(tmp_path,monkeypatch)
    path.with_suffix('.json').write_text('{"version":1,"version":1}')
    with pytest.raises(a.CompactError,match='Duplicate manifest'):a.read(path)
    manifest['anchor_sha256']='bad';manifest_write(path,manifest)
    with pytest.raises(a.CompactError,match='Invalid anchor_sha256'):a.read(path)


def test_column_order_inheritance_and_missing_payload(tmp_path,monkeypatch):
    path,_,_,manifest=case(tmp_path,monkeypatch);p=pd.read_parquet(path)
    payload_write(path,p[p.columns[::-1]],manifest)
    with pytest.raises(a.CompactError,match='fields/order'):a.read(path)
    payload_write(path,p,manifest);manifest['inherited']=manifest['inherited'][::-1];manifest_write(path,manifest)
    with pytest.raises(a.CompactError,match='Inherited fields/order'):a.read(path)


def test_new_fields_cannot_disappear_or_override_inherited_fields(tmp_path,monkeypatch):
    path,_,_,manifest=case(tmp_path,monkeypatch);p=pd.read_parquet(path)
    payload_write(path,p.drop(columns='x1'),manifest)
    with pytest.raises(a.CompactError,match='fields/order'):a.read(path)
    p['M']=99.;payload_write(path,p,manifest)
    with pytest.raises(a.CompactError,match='fields/order|Inherited'):a.read(path)


def test_dtype_duplicate_keys_and_future_guard(tmp_path,monkeypatch):
    path,_,_,manifest=case(tmp_path,monkeypatch);p=pd.read_parquet(path)
    changed=p.copy();changed['state']=changed.state.astype('int32');payload_write(path,changed,manifest)
    with pytest.raises(a.CompactError,match='overlap'):a.read(path)
    changed=p.copy();changed.loc[1,['ticker','date']]=changed.loc[0,['ticker','date']].to_numpy();payload_write(path,changed,manifest)
    with pytest.raises(a.CompactError,match='Duplicate row keys'):a.read(path)
    changed=p.copy();changed.loc[0,'tp']=pd.Timestamp('2026-03-02');payload_write(path,changed,manifest)
    with pytest.raises(a.CompactError,match='authorized boundary'):a.read(path)


def test_n_before519_and_noncanonical_path_are_rejected(tmp_path,monkeypatch):
    path,_,_,_=case(tmp_path,monkeypatch,n=518)
    with pytest.raises(a.CompactError,match='n>=519'):a.read(path)
    path=tmp_path/'elsewhere/H519_P5_full_h1.parquet'
    with pytest.raises(a.CompactError,match='Noncanonical'):a.read(path)


def metrics_module():
    spec=importlib.util.spec_from_file_location('compact519_metrics_audit',CHECKERS/'krugi153_155.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_old_reader_bypasses_decoder_exactly(monkeypatch):
    m=metrics_module();sentinel=object();calls=[]
    monkeypatch.setattr(m.pd,'read_parquet',lambda path:calls.append(path) or sentinel)
    monkeypatch.setattr(m,'compact_reader',lambda:pytest.fail('Legacy path must not invoke compact reader'))
    path=Path('not-opened.parquet')
    assert m.saved_frame(518,path) is sentinel and calls==[path]


def test_new_metrics_reader_restores_inherited_fields(tmp_path,monkeypatch):
    path,_,expected,_=case(tmp_path,monkeypatch);m=metrics_module()
    monkeypatch.setattr(m,'compact_reader',lambda:a)
    pd.testing.assert_frame_equal(m.saved_frame(519,path),expected,check_exact=True)


def review_module():
    spec=importlib.util.spec_from_file_location('compact519_review_audit',CHECKERS/'review_audit.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_review_restores_D_and_dividend_share(tmp_path,monkeypatch):
    path,anchor,full,manifest=case(tmp_path,monkeypatch)
    expected=pd.concat([full.iloc[[0]]]*17,ignore_index=True)
    expected['ticker']=[f'T{i:02}' for i in range(17)]
    expected['D']=[0.]*8+[.1]*9
    anchor_columns=pd.read_parquet(anchor).columns
    expected[anchor_columns].to_parquet(anchor,index=False)
    manifest['anchor_sha256']=a.sha256(anchor)
    payload_write(path,expected[[c for c in expected if c not in manifest['inherited']]],manifest)
    m=review_module();monkeypatch.setattr(m,'compact_reader',lambda:a)
    decoded=m.read_forecast(path,519)
    pd.testing.assert_frame_equal(decoded,expected,check_exact=True)
    summary,_=m.calculations(decoded,'H519_P5')
    np.testing.assert_allclose(summary['div_share'],9/17,rtol=1e-14,atol=1e-14)
    assert np.isfinite(summary['div_share'])


def test_review_before519_uses_unchanged_reader(monkeypatch):
    m=review_module();sentinel=object();calls=[]
    monkeypatch.setattr(m.pd,'read_parquet',lambda path:calls.append(path) or sentinel)
    monkeypatch.setattr(m,'compact_reader',lambda:pytest.fail('Legacy review must not use compact reader'))
    path=Path('not-opened.parquet')
    assert m.read_forecast(path,518) is sentinel and calls==[path]
