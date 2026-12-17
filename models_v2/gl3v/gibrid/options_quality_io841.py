"""Released24 forecast loader, immutable old20 and original native labels/masks."""
from hashlib import sha256
import numpy as np
from .a1_input840 import ROOT
from .options_lineage841 import opaque


def values_hash(value):
    return sha256(np.ascontiguousarray(value,dtype='<f8').tobytes()).hexdigest()


def load(key, reference, head_record, lineage_record, old_exposure):
    native = lineage_record['civil_native']
    paths = [ROOT/row['path'] for row in reference.values()]+[ROOT/native['path']]
    expected = [row['sha256'] for row in reference.values()]+[native['sha256']]
    current_path = ROOT/'early_841_heads'/head_record['file']
    paths.append(current_path);expected.append(head_record['sha256'])
    for path,sha in zip(paths,expected):
        if opaque(path) != sha: raise ValueError('OPTIONS841_QUALITY_BODY_CHANGED_BEFORE_DECODE')
    from .a1_quality_io840 import load as old_load
    names,s,y,base = old_load(key,reference,reference['840'])
    if values_hash(y) != old_exposure['labels_sha256'] or list(base) != old_exposure['rules']:
        raise ValueError('OPTIONS841_QUALITY_ORIGINAL20_LABEL_IDENTITY')
    if {r:values_hash(v) for r,v in base.items()} != old_exposure['forecasts_sha256']:
        raise ValueError('OPTIONS841_QUALITY_ORIGINAL20_FORECAST_IDENTITY')
    tag,block,h_text = key.split('_');h=int(h_text)
    with np.load(ROOT/native['path'],allow_pickle=False) as data:
        if str(data['tag']) != tag or str(data['block']) != block or int(data['h']) != h:
            raise ValueError('OPTIONS841_QUALITY_NATIVE_H_BRANCH')
        np.testing.assert_array_equal(data['s'],s);np.testing.assert_array_equal(data['names'],names)
        np.testing.assert_array_equal(data['Y'],y);np.testing.assert_array_equal(data['L_J'],base['L_J'])
        positive=y>0
        if not ((s[:,None]<data['v'])[positive].all() and (data['v']<=data['end'])[positive].all()):
            raise ValueError('OPTIONS841_QUALITY_ORIGINAL_TARGET_MATURITY')
        end=data['end'].copy()
    with np.load(current_path,allow_pickle=False) as data:
        if str(data['tag']) != tag or str(data['block']) != block or int(data['h']) != h:
            raise ValueError('OPTIONS841_QUALITY_CANDIDATE_H_BRANCH')
        for field,value in (('s',s),('names',names),('query_LJ',base['L_J']),('end',end),
                            ('rules',['A841','L841','S841','K841'])):
            np.testing.assert_array_equal(data[field],value)
        for rule,value in zip(('A841','L841','S841','K841'),data['forecasts']): base[rule]=value.copy()
    from .options_quality_math841 import RULES
    if tuple(base) != RULES: raise ValueError('OPTIONS841_QUALITY_EXACT24_ORDER')
    for path,sha in zip(paths,expected):
        if opaque(path) != sha: raise ValueError('OPTIONS841_QUALITY_BODY_CHANGED_AFTER_DECODE')
    return names,s,y,base
