"""Independent841 entry/NPZ whitelist/sealer fixtures. No actual data readers."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid import options_native841 as native, options_cohort841 as cohort

R=Path(__file__).resolve().parents[4]


def reader_fixture():
    seen=[]
    class Archive:
        def __init__(self,fields):self.fields=fields
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def __getitem__(self,key):
            seen.append(key);assert key in self.fields, 'UNDECLARED_NPZ_FIELD:'+key
            assert key not in ('Y','y','r','rho','beta','forecasts','loss')
            return self.fields[key]
    s=np.array(['2015-02-02','2015-02-03'],dtype='datetime64[D]')
    v=np.array([['2015-02-04','2015-02-10','2015-03-10'],['2015-02-05','2015-02-11','2015-03-11']],dtype='datetime64[D]')
    for h in (1,5,22):
        key=f'full_2015Q1_{h}';hi=native.H.index(h);lj=np.full((2,17),float(h))
        fields={k:np.empty(0) for k in native.FIELDS}
        fields.update(names=np.array(native.NAMES),query_s=s,query_LJ=lj,target_anchor=np.array(f'L_J_h{h}'))
        private=dict(active=np.ones(17,bool))
        own=dict(h=np.array(h),tag=np.array('full'),block=np.array('2015Q1'),s=s,
                 names=np.array(native.NAMES),L_J=lj,v=np.broadcast_to(v[:,hi,None],(2,17)),end=np.datetime64('2015-03-31'))
        lineage=dict(records={key:{'native835':dict(path='old.npz',sha256='x'),
            'legacy_private_active':dict(path='Q.npz',sha256='x',allowed_fields=['active']),
            'civil_native':dict(path='own.npz',sha256='x')}})
        with patch.object(native,'opaque',return_value='x'),patch.object(np,'load',side_effect=[Archive(fields),Archive(private),Archive(own)]):
            assert native.native(lineage,key)['legacy_active'].all()
        index=np.array([4,8]);logs=[]
        def loader(*a,**k):logs.append(1);return Archive(own)
        with patch.object(cohort,'opaque',return_value='x'),patch.object(np,'load',side_effect=loader):
            keys,rows=cohort.references('full',h,s,index,v,np.array([float(h)]*2),lineage)
            assert list(keys)==[key,key] and list(rows)==[0,1] and len(logs)==1
            wrong=v.copy();wrong[:,hi]+=np.timedelta64(1,'D')
            try:cohort.references('full',h,s,index,wrong,np.array([float(h)]*2),lineage)
            except AssertionError:pass
            else:raise AssertionError('WRONG_H_TARGET_DATE_ACCEPTED')
    return len(seen)


def closure_fixture():
    path=R/'docs/plany/gibrid/prospective_841/seal_input_code.py'
    spec=importlib.util.spec_from_file_location('readonly_sealer_fixture',path)
    sealer=importlib.util.module_from_spec(spec);spec.loader.exec_module(sealer)
    with tempfile.TemporaryDirectory() as directory:
        root=Path(directory).resolve();(root/'pkg/sub').mkdir(parents=True)
        source={'pkg/__init__.py':'from . import leaf\n','pkg/leaf.py':'VALUE=1\n',
            'pkg/main.py':'from .sub import worker\ndef f():\n from . import late\n',
            'pkg/late.py':'VALUE=2\n','pkg/sub/__init__.py':'from . import helper\n',
            'pkg/sub/helper.py':'VALUE=3\n','pkg/sub/worker.py':'from .. import leaf\n'}
        for name,text in source.items():(root/name).write_text(text)
        with patch.object(sealer,'REPO',root):
            actual=sealer.dependencies([root/'pkg/main.py'])
        assert {p.relative_to(root).as_posix() for p in actual}==set(source)
    tree=ast.parse(path.read_text());text=path.read_text()
    assert 'source_metadata_sha256' in text and 'files.add(source_metadata)' in text
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='__import__' for n in ast.walk(tree))
    return sealer


def entry_fixture():
    program="""import builtins,json,tempfile
from pathlib import Path
original=builtins.__import__
def deny(name,*a,**k):
 if any(s in name for s in ('numpy','pandas','pyarrow','source_cboe_dated_close_api.api','options_replay841','options_native841','options_source841')): raise AssertionError('READER_BEFORE_PURPOSE:'+name)
 return original(name,*a,**k)
builtins.__import__=deny
from models_v2.gl3v.gibrid import options_input841 as entry,options_guard841 as guard
with tempfile.TemporaryDirectory() as t:
 guard.AUTH=Path(t)/'false.json';guard.AUTH.write_text(json.dumps({'scope':guard.SCOPE,'input_read_allowed':False}))
 entry.OUT=Path(t)/'must_not_exist'
 try:entry.run()
 except ValueError as e:assert str(e)=='OPTIONS841_INPUT_READ_NOT_GRANTED'
 else:raise AssertionError('PURPOSE_BYPASS')
 assert not entry.OUT.exists()
"""
    subprocess.run(['python3','-W','error','-c',program],cwd=R,check=True,capture_output=True)


if __name__=='__main__':
    calls=reader_fixture();closure_fixture();entry_fixture()
    print(json.dumps(dict(passed=True,invented_NPZ_field_accesses=calls,exact_distinct_h_targets=True,
        quarter_group_reads=True,sealer_relative_alias_parent_init_lateimport_closure=True,
        actual_source_reads=0,actual_native_reads=0,actual_Y_reads=0,head_fits=0),sort_keys=True))
