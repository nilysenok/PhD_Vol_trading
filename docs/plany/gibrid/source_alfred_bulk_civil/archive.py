"""Finite-only read API. Carrier/union-grid provenance is a separate audit call."""
from datetime import date,timedelta
from hashlib import sha256
import json
from pathlib import Path
from .spec import batches
from .schema import metadata
from .table import selected,digest


class IncompleteCollection(RuntimeError):pass
class SourceNotAdmitted(RuntimeError):pass


class BulkArchive:
    def __init__(self,root,rows=None,numeric_source_authorized=False):
        self.root=Path(root);self.numeric=numeric_source_authorized
        self.rows={r['batch_id']:r for r in (rows if rows is not None else batches())}
        self.keys={(r['series'],d):r['batch_id'] for r in self.rows.values() for d in r['vintages'].split()}
        self.cache={};self.columns={}

    def _load(self,batch):
        if not self.numeric:raise SourceNotAdmitted('explicit source numeric authorization required')
        if batch in self.cache:return self.cache[batch]
        path=self.root/'results'/(batch+'.json')
        if not path.exists():raise IncompleteCollection('NO_COLLECTION: '+batch)
        record=json.loads(path.read_text());assert record['kind']=='BULK_CARRIER_NETWORK'
        assert record['status_kind']=='CARRIER_METADATA_ACCEPTED'
        relative=Path(record['carrier_file']);assert not relative.is_absolute() and '..' not in relative.parts
        body=(self.root/relative).read_bytes();assert sha256(body).hexdigest()==record['carrier_sha256']
        checked=metadata(body,self.rows[batch]);assert checked==record['metadata']
        self.cache[batch]=(record,checked,body);return self.cache[batch]

    def _column(self,origin,series):
        origin=date.fromisoformat(str(origin));vintage=str(origin-timedelta(days=2))
        batch=self.keys.get((series,vintage))
        if batch is None:raise IncompleteCollection('NO_COLLECTION: outside exact civil source grid')
        record,meta,body=self._load(batch);key=(batch,vintage)
        if key not in self.columns:self.columns[key]=selected(body,self.rows[batch],meta,vintage,True)
        return origin,vintage,record,meta,self.columns[key]

    def state(self,origin,series):
        origin,vintage,_,_,finite=self._column(origin,series)
        d,value=finite[-1] if finite else (None,None)
        return dict(api_version='LAST_FINITE21_V1',origin=str(origin),series=series,vintage=vintage,
            known=d is not None,status='KNOWN_FINITE' if d else 'NO_FINITE_IN_WINDOW',value=value,
            observation_date=str(d) if d else None,age_at_origin_days=(origin-d).days if d else None,
            age_at_vintage_days=(date.fromisoformat(vintage)-d).days if d else None)

    def audit_provenance(self,origin,series):
        _,vintage,record,meta,finite=self._column(origin,series)
        column=meta['vintage_order'].index(vintage)+1
        return dict(mode='DERIVED_BULK_SNAPSHOT',carrier_zip_sha256=meta['zip_sha256'],
            member_sha256=meta['member_sha256'][meta['data_member']],column_name=meta['header'][column],
            column_ordinal=column,carrier_window=meta['requested_window'],
            logical_window=[str(date.fromisoformat(vintage)-timedelta(days=21)),vintage],
            finite_snapshot_sha256=digest(finite),carrier_receipt_utc=record['carrier_receipt_utc'],
            audit_only=True,source_model_admission=False,predictor_admission=False)

    def model_states(self,*args,**kwargs):
        raise SourceNotAdmitted('independent source/model admission remains separate')
