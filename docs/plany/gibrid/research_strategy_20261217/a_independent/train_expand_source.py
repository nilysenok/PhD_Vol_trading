"""One ROOT-authorized three-column training projection, no2018 numeric fields."""
import json
from pathlib import Path
from .train_firstcut import REPO


def load(root_authorized=False):
    if root_authorized is not True:raise PermissionError('independent all13 source GO absent')
    from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.readers import HERE,opaque
    c=json.loads((HERE/'SOURCE_CONTRACT.json').read_text());lock=REPO/c['qualified_reader_lock_path']
    if opaque(lock)!=c['qualified_reader_lock_sha256']:raise ValueError('qualified113 lock changed')
    for path,expected in json.loads(lock.read_text())['files'].items():
        if opaque(REPO/path)!=expected:raise ValueError('qualified113 code changed')
    for path,expected in c['code_chain_sha256'].items():
        if opaque(REPO/path)!=expected:raise ValueError('qualified resolver code changed')
    if opaque(REPO/c['source_metadata'])!=c['source_metadata_sha256']:raise ValueError('qualified source metadata changed')
    raw=Path(c['source_path'])
    if opaque(raw)!=c['source_file_sha256']:raise ValueError('qualified whole95321 changed')
    from models_v2.gl3v.gibrid.krug39_41_core import PRICE
    if PRICE.resolve()!=raw.resolve():raise ValueError('qualified raw resolver changed')
    import pandas as pd
    frame=pd.read_parquet(raw,columns=['date','ticker','rv'],
                          filters=[('date','>=',pd.Timestamp('2014-06-09')),('date','<',pd.Timestamp('2018-01-01'))])
    if opaque(raw)!=c['source_file_sha256']:raise ValueError('raw changed during training projection')
    if not ((frame.date>=pd.Timestamp('2014-06-09'))&(frame.date<pd.Timestamp('2018-01-01'))).all():
        raise ValueError('all13 training projection outside fixed clock')
    return frame
