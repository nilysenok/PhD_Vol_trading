"""Typed source metadata only; missing collection never becomes provider NA."""
from datetime import date
import hashlib,json
from .contract import IncompleteCollection,GateError,require,key,load_plan
from .gates import validate
from .storage import Ledger

class MetadataArchive:
    def __init__(self,root,rows=None):
        self.ledger=Ledger(root)
        self.rows={(r['origin'],r['series']):r for r in (rows if rows is not None else load_plan())}
    def state(self,origin,series):
        row=self.rows.get((str(origin),series))
        require(row is not None,'origin/series outside frozen request grid')
        record=self.ledger.existing(row)
        if record is None:raise IncompleteCollection('NO_COLLECTION: '+key(row))
        require(record['status_kind']=='ACCEPTED','source result rejected: STOP')
        body=(self.ledger.root/record['body']).read_bytes()
        require(hashlib.sha256(body).hexdigest()==record['body_sha256'],'source body changed')
        response=dict(requested_url=record['requested_url'],final_url=record['final_url'],
            status=record['status'],headers=record['headers'],body=body,error=record.get('error'))
        parsed=validate(row,response);points=parsed['points']
        finite=[(d,v) for d,v in points if v is not None]
        last=points[-1] if points else (None,None)
        status='PROVIDER_EMPTY' if not points else ('PROVIDER_NA' if last[1] is None else 'KNOWN_FINITE')
        s=date.fromisoformat(str(origin))
        return dict(origin=str(origin),series=series,required_vintage=row['vintage'],status=status,
            known=status=='KNOWN_FINITE',value=str(last[1]) if last[1] is not None else None,
            observation_date=str(last[0]) if last[0] else None,
            observation_age_days=(s-last[0]).days if last[0] else None,
            last_finite_date=str(finite[-1][0]) if finite else None,
            last_finite_value=str(finite[-1][1]) if finite else None,
            last_finite_age_days=(s-finite[-1][0]).days if finite else None,
            vintage_age_days=(s-date.fromisoformat(row['vintage'])).days,
            body_sha256=record['body_sha256'],source_model_admission=False,predictor_admission=False)
    def model_states(self,*args,**kwargs):
        raise GateError('Source-only archive; no source-model/predictor admission')
