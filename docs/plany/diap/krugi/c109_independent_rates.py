"""Own lossless serialization of inherited effective-rate evidence, no rate loading."""
import pandas as pd
from c104_provenance import selected_digest


def attach(view):
    market=view['market'];metadata=view['metadata']
    if 'c105_rate_evidence' not in market:
        metadata['rate_evidence']='notprovided_synthetic_unqualified; not valid actual-R proof'
        return view
    schema={}
    for key,series in market['c105_rate_evidence'].items():
        view['tables']['c105_'+key]=pd.DataFrame(dict(date=series.index,nominal_rate=series.to_numpy()))
        schema[key]=dict(name=series.name,index_name=series.index.name,dtype=str(series.dtype),
                         sha256=selected_digest(series))
    metadata.update(rate_view_id=market['c105_rate_view'],rate_view_proof=market['c105_rate_proof'],
                    rate_evidence_schema=schema)
    return view
