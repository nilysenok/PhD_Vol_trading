"""Bound selected existing inputs/labels and plain diagnostic NPZ codec."""
import json
from hashlib import sha256
import numpy as np
from .architecture_deep_guard import ROOT
FIELDS='tag block h cut end names s active policy take train_s train_v train_source_coordinates train_source_c XA Xq geometry_origins geometry_means geometry_c_mean geometry_knots geometry_knots_valid geometry_weights geometry_origin_weight_num geometry_origin_weight_den tau full_spectrum query_LJ query_z query_C query_level query_u query_common_ready query_joint_ready query_source_known query_source_date query_source_coordinates query_source_ratio query_source_snapshot_versions'.split()


def load(key,row,lineage,exposure):
    with np.load(ROOT/'early_841_heads'/row['file'],allow_pickle=False) as file:
        a={k:file[k].copy() for k in FIELDS if k in file.files}
        h={k:file[k].copy() for k in ('head_policy','query_ready','forecasts','eta')}
        if str(h['head_policy'])=='FULL':h.update({r+'_'+k:file[r+'_'+k].copy() for r in 'ALS' for k in ('private','shared')})
    native=lineage['records'][key]['civil_native']
    with np.load(ROOT/native['path'],allow_pickle=False) as file:
        y=file['Y'].copy();v=file['v'].copy()
        for k in ('names','s','h','tag','block','end'):np.testing.assert_array_equal(a[k],file[k])
        np.testing.assert_array_equal(a['query_LJ'],file['L_J'])
    def hashed(value):return sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()
    assert hashed(y)==exposure['labels_sha256']
    for i,rule in enumerate(('A841','L841','S841','K841')):assert hashed(h['forecasts'][i])==exposure['forecasts_sha256'][rule]
    h.update({k:a[k] for k in ('tag','block','h','cut','end','names','s','query_LJ','active')})
    return a,h,y,v


def decode(path):
    with np.load(path,allow_pickle=False) as file:
        references=[]
        def visit(value):
            if isinstance(value,dict):
                if set(value)=={'__array__'}:
                    references.append(value['__array__']);return file[value['__array__']].copy()
                return {k:visit(v) for k,v in value.items()}
            if isinstance(value,list):return [visit(v) for v in value]
            return value
        result=visit(json.loads(str(file['metadata_json'])))
        assert len(references)==len(set(references)) and set(file.files)==set(references)|{'metadata_json'}
        return result


def compare(actual,expected,path='root'):
    if isinstance(expected,dict):
        assert isinstance(actual,dict) and set(actual)==set(map(str,expected)),path
        for key,value in expected.items():compare(actual[str(key)],value,path+'.'+str(key))
    elif isinstance(expected,(list,tuple)):
        assert len(actual)==len(expected),path
        for i,(x,y) in enumerate(zip(actual,expected)):compare(x,y,path+'.'+str(i))
    elif isinstance(expected,np.ndarray):
        actual=np.asarray(actual);assert actual.shape==expected.shape,path
        if expected.dtype.kind in 'fc':np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-11,equal_nan=True,err_msg=path)
        else:np.testing.assert_array_equal(actual,expected,err_msg=path)
    elif isinstance(expected,(float,np.floating)):np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-11,err_msg=path)
    elif isinstance(expected,np.datetime64):assert actual==str(expected),path
    elif isinstance(expected,np.generic):compare(actual,expected.item(),path)
    else:assert actual==expected,path
