"""Concrete cached DEV input provider; actual decoder is behind the NEW grant."""
from dataclasses import dataclass
from datetime import date,datetime
from types import MappingProxyType
from hashlib import sha256
import json
from . import guard as G

@dataclass(frozen=True)
class Provider:
    _rows:object
    _versions:tuple
    _permit:object
    def pair(self,origin):
        if not isinstance(origin,date) or isinstance(origin,datetime) or not date(2014,1,1)<=origin<=date(2018,12,31):raise G.Stop('STOP_CBOE_DEV_ORIGIN_SCOPE')
        G.require(self._permit)
        from .core import pair
        return pair(self._rows['VIX'],self._rows['VIX3M'],origin,self._versions)

def load(model_DEV_source_grant):
    permit,info=G.authorize(model_DEV_source_grant)
    # Both immutable bodies and metadata bindings BEFORE importing the CLOSE parser.
    bodies={}
    for r in info['source_records']:
        G.need(G.sha(G.ROOT/r['metadata_record'])==r['metadata_record_sha256'],'STOP_SOURCE_METADATA_RECORD')
        blob=(G.ROOT/r['body']).read_bytes();G.need(sha256(blob).hexdigest()==r['body_sha256'],'STOP_SOURCE_SNAPSHOT_BODY')
        bodies[r['series']]=blob
    G.need(set(bodies)=={'VIX','VIX3M'} and len(info['source_records'])==2,'STOP_EXACT_PAIR_SNAPSHOTS')
    from ..source_cboe_dated_close_dev.reader import read_close_rows
    from .core import validate_rows
    parsed={}
    for r in info['source_records']:
        rows=read_close_rows(bodies[r['series']]);validate_rows(rows)
        dates=sha256(json.dumps([str(row.date) for row in rows]).encode()).hexdigest()
        G.need(len(rows)==r['DEV_rows'] and dates==r['DEV_dates_sha256'],'STOP_VALIDATED_DATE_GRID')
        parsed[r['series']]=tuple(rows)
    versions=tuple((r['series'],r['body_sha256']) for r in sorted(info['source_records'],key=lambda x:x['series']))
    return Provider(MappingProxyType(parsed),versions,permit)
