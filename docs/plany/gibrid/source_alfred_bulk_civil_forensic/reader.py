"""Forensic prefix maps with retained future evidence; not a valid source API."""
from datetime import date,timedelta
from hashlib import sha256
import re
from ..source_alfred_bulk_parity.metadata import Schema,inspect,need
from ..source_alfred_bulk_parity.parity import raw_rows

def raw_prefixes(body,row):
    ds=tuple(row['vintages'].split());schema=Schema(row['series'],ds,row['obs_start'],row['obs_end'],
        'README.txt','vintages_starting_'+ds[0]+'.csv',max_uncompressed=5000000)
    meta=inspect(body,schema);need(meta['vintage_order']==ds,'exact ordered vintage headers')
    raw=raw_rows(meta['data_remainder'],',',len(ds)+1,row['obs_start'],row['obs_end'])
    prefixes={};future=[]
    for ordinal,v in enumerate(ds):
        start=date.fromisoformat(v)-timedelta(days=21);finite={}
        for d,values in raw.items():
            token=values[ordinal]
            if str(d)>v:
                if token not in ('.',''):
                    kind='NUMBER_LIKE_STRING' if re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token) else 'OTHER_RAW_STRING'
                    future.append(dict(batch_id=row['batch_id'],series=row['series'],vintage=v,observation_date=str(d),
                        token_category=kind,raw_token_sha256=sha256(token.encode()).hexdigest()))
            elif d>=start and token not in ('.',''):finite[str(d)]=token
        prefixes[(row['series'],v)]=finite
    return prefixes,future
