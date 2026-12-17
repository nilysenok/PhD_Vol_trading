"""Fake qualification/projection tests; never opens source bytes or artifacts."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import pandas as pd
from . import train_firstcut as caller


def run():
    with patch.object(Path,'read_text',side_effect=AssertionError('read before GO')):
        for action in (caller.preflight,caller.load_past):
            try:action()
            except PermissionError:pass
            else:raise AssertionError('default actual entry accepted')
    def git(args,**kwargs):return (caller.REPO/args[2].removeprefix('HEAD:')).read_bytes()
    with patch.object(caller.subprocess,'check_output',git):caller.preflight(True)
    root=caller.REPO;here=Path('/fake/qualified')
    contract=dict(qualified_reader_lock_path='fake_lock',qualified_reader_lock_sha256='1'*64,
                  code_chain_sha256={'fake_resolver':'2'*64},source_metadata='fake_csv',source_metadata_sha256='3'*64,
                  source_path='/fake/raw',source_file_sha256='4'*64)
    expected={str(root/'fake_lock'):'1'*64,str(root/'fake_closure'):'5'*64,
              str(root/'fake_resolver'):'2'*64,str(root/'fake_csv'):'3'*64,'/fake/raw':'4'*64}
    seen=[]
    def opaque(path):seen.append(str(path));return expected[str(path)]
    def text(path,*args,**kwargs):
        if path==here/'SOURCE_CONTRACT.json':return json.dumps(contract)
        if path==root/'fake_lock':return json.dumps(dict(files={'fake_closure':'5'*64}))
        raise AssertionError('unexpected metadata/data path')
    modules={'models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers':SimpleNamespace(HERE=here,opaque=opaque),
             'models_v2.gl3v.gibrid.krug39_41_core':SimpleNamespace(PRICE=Path('/fake/raw'))}
    reads=[]
    def parquet(path,columns,filters):
        assert set(expected)<=set(seen) and str(path)=='/fake/raw'
        assert columns==['date','ticker','rv']
        assert filters==[('date','>=',pd.Timestamp('2014-06-09')),('date','<',pd.Timestamp('2015-01-01'))]
        reads.append(1)
        return pd.DataFrame(dict(date=pd.to_datetime(['2014-06-09','2014-12-31']),ticker=['AFLT','AFLT'],rv=[1.,2.]))
    with patch.object(Path,'read_text',text),patch.dict(sys.modules,modules),patch.object(pd,'read_parquet',parquet):
        result=caller.load_past(True);assert len(result)==2 and len(reads)==1 and seen.count('/fake/raw')==2
        for target in ('/fake/raw',str(root/'fake_csv'),str(root/'fake_closure')):
            modules['models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers'].opaque=lambda path: '0'*64 if str(path)==target else expected[str(path)]
            reads.clear()
            try:caller.load_past(True)
            except ValueError:pass
            else:raise AssertionError('changed qualification accepted')
            assert not reads
    return dict(passed=True,default_before_reads=True,projection='date/ticker/rv only 2014Jun09..<2015Jan01',
                actual_source_reads=0,actual_model_fits=0)


if __name__=='__main__':print(run())
