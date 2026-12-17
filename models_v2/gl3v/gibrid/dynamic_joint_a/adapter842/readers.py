"""Lazy qualified readers; default deny, root source purpose still required later."""
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).parent;REPO=HERE.parents[4]


def opaque(path):
    value=sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):value.update(chunk)
    return value.hexdigest()


def require_root(root_read_allowed):
    if root_read_allowed is not True:raise PermissionError('842_ROOT_SOURCE_PURPOSE_NOT_GRANTED')


def source(end,root_read_allowed=False):
    if end not in ('2016-12-31','2018-12-31'):raise ValueError('842_DEV_ENDPOINT_ONLY')
    require_root(root_read_allowed)
    c=json.loads((HERE/'SOURCE_CONTRACT.json').read_text())
    lock_path=REPO/c['qualified_reader_lock_path']
    if opaque(lock_path)!=c['qualified_reader_lock_sha256']:raise ValueError('842_QUALIFIED_READER_LOCK_CHANGED')
    closure=json.loads(lock_path.read_text())['files']
    for relative,expected in closure.items():
        if opaque(REPO/relative)!=expected:raise ValueError('842_QUALIFIED_CODE_CLOSURE_CHANGED:'+relative)
    for relative,expected in c['code_chain_sha256'].items():
        if opaque(REPO/relative)!=expected:raise ValueError('842_QUALIFIED_READER_CHANGED')
    if opaque(REPO/c['source_metadata'])!=c['source_metadata_sha256']:raise ValueError('842_SOURCE_METADATA_CHANGED')
    if opaque(c['source_path'])!=c['source_file_sha256']:raise ValueError('842_RAW_VERSION_CHANGED')
    from models_v2.gl3v.gibrid.screen591 import source as qualified
    from models_v2.gl3v.gibrid.krug39_41_core import PRICE
    if PRICE.resolve()!=Path(c['source_path']).resolve():raise ValueError('842_RESOLVED_PRICE_PATH_CHANGED')
    frame=qualified(end)
    if opaque(c['source_path'])!=c['source_file_sha256']:raise ValueError('842_SOURCE_CHANGED_DURING_READ')
    from .frame import SourceFrame
    return SourceFrame(frame,end)


def native_metadata(key,root_read_allowed=False):
    require_root(root_read_allowed)
    from .keys import native,schedule
    if key not in schedule():raise ValueError('842_NATIVE54_SCOPE')
    c=json.loads((HERE/'SOURCE_CONTRACT.json').read_text());path=REPO/c['lineage_path']
    if opaque(path)!=c['lineage_sha256']:raise ValueError('842_IMMUTABLE_NATIVE_LINEAGE_CHANGED')
    lineage=json.loads(path.read_text());row=lineage['records'][key]['native835']
    path=REPO/'docs/plany/gibrid'/row['path']
    if opaque(path)!=row['sha256']:raise ValueError('842_NATIVE835_VERSION_CHANGED')
    import numpy as np
    with np.load(path,allow_pickle=False) as packet:
        result=native(packet,key)  # Only names/query_s; no train_v/Y/LJ or forecasts.
    return result
