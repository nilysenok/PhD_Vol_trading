"""Exact54 existing HEAD/QUALITY decoder, called only after SAME-purpose gate."""
import numpy as np
from models_v2.gl3v.gibrid.a1_input840 import ROOT
from models_v2.gl3v.gibrid.options_lineage841 import opaque

FIELDS={'tag','block','h','cut','end','names','s','active','policy','take','train_s','train_v',
    'train_source_coordinates','train_source_c','XA','Xq','geometry_origins','geometry_means',
    'geometry_c_mean','geometry_knots','geometry_knots_valid','geometry_weights',
    'geometry_origin_weight_num','geometry_origin_weight_den','tau','full_spectrum',
    'query_LJ','query_z','query_C','query_level','query_u','query_common_ready','query_joint_ready',
    'query_source_known','query_source_date','query_source_coordinates','query_source_ratio',
    'query_source_snapshot_versions'}


def load(key,record,identity,lineage,exposure):
    from models_v2.gl3v.gibrid.options_quality_io841 import load as quality_load,values_hash
    names,s,y,forecasts=quality_load(key,identity['arrays'][key],record,lineage['records'][key],identity['old840_exposure'][key])
    if values_hash(y)!=exposure['labels_sha256'] or list(forecasts)!=exposure['rules'] or \
        {r:values_hash(v) for r,v in forecasts.items()}!=exposure['forecasts_sha256']:
        raise ValueError('841_DEEP_EXACT_QUALITY_EXPOSURE_CHANGED')
    path=ROOT/'early_841_heads'/record['file'];native=lineage['records'][key]['civil_native']
    if record['file']!=key+'.npz' or opaque(path)!=record['sha256'] or opaque(ROOT/native['path'])!=native['sha256']:
        raise ValueError('841_DEEP_BODY_CHANGED_BEFORE_DECODE')
    with np.load(path,allow_pickle=False) as data:
        arrays={field:data[field].copy() for field in FIELDS if field in data.files}
        needed={'head_policy','query_ready','forecasts','eta'}
        if str(data['head_policy'])=='FULL':needed|={r+'_'+part for r in 'ALS' for part in ('private','shared')}
        head={field:data[field].copy() for field in needed}
        head.update({field:arrays[field] for field in ('tag','block','h','cut','end','names','s','query_LJ','active')})
    with np.load(ROOT/native['path'],allow_pickle=False) as data:
        v=data['v'].copy();np.testing.assert_array_equal(data['Y'],y)
    np.testing.assert_array_equal(arrays['names'],names);np.testing.assert_array_equal(arrays['s'],s)
    for i,rule in enumerate(('A841','L841','S841','K841')):
        np.testing.assert_array_equal(head['forecasts'][i],forecasts[rule])
    if opaque(path)!=record['sha256'] or opaque(ROOT/native['path'])!=native['sha256']:
        raise ValueError('841_DEEP_BODY_CHANGED_AFTER_DECODE')
    return arrays,head,y,v
