"""Role-restricted input reconstruction. Requires externally pinned evidence. No launcher."""
import io
import json
import re

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from r05_adapter import END, START, Selected, assemble, bind, compare_input_proofs, fingerprints, require
from r05_nominal import KEYS, recover, verify_rates
from r05_projection import (CAMPAIGN, POLICY, aux1734, digest, pinned, prices, project, unique)


def select_raw(raw, schema):
    require(set(schema) == {'type', 'shape', 'index_dtype', 'index_names', 'name', 'dtype'}
            and schema['type'] == 'Series' and schema['name'] == 'stavka' and schema['dtype'] == 'float64'
            and schema['index_names'] == [None] and schema['index_dtype'] == 'datetime64[ns]',
            'RAW Series schema')
    key = '__index_level_0__'
    parquet = pq.ParquetFile(io.BytesIO(raw))
    meta = parquet.metadata
    require(meta.num_row_groups > 0 and meta.num_columns == 2 and
            parquet.schema_arrow.names == ['__series_value__', key] and
            str(parquet.schema_arrow.field(key).type) == 'timestamp[ns]' and
            str(parquet.schema_arrow.field(0).type) == 'double' and
            schema['shape'] == [meta.num_rows], 'RAW physical schema')
    bounds = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        values = group.column(0).statistics
        require(values is not None and values.has_min_max and values.null_count == 0
                and values.num_values == group.num_rows and np.isfinite([values.min, values.max]).all(),
                'RAW value metadata')
        stats = group.column(1).statistics
        require(stats is not None and stats.has_min_max and stats.null_count == 0
                and stats.num_values == group.num_rows and stats.max <= END, 'RAW upper bound')
        bounds.append((pd.Timestamp(stats.min), pd.Timestamp(stats.max)))
    low = min(a for a, _ in bounds)
    require(low <= START and max(b for _, b in bounds) == END and
            meta.num_rows == (END-low).days+1, 'RAW complete range')
    frame = pq.read_table(io.BytesIO(raw), columns=['__series_value__', key],
                          filters=[(key, '>=', START), (key, '<=', END)]).to_pandas()
    require(list(frame) == ['__series_value__'] and frame.index.name is None, 'RAW selected shape')
    day = frame.iloc[:,0].rename(schema['name'])
    recover(day)
    return day


def raw1734(folder, pins):
    front = json.loads(pinned(folder, 'inputs.json', pins['inputs']), object_pairs_hook=unique)
    published = json.loads(pinned(folder, 'selected/manifest.json', pins['manifest']), object_pairs_hook=unique)
    require(front == published and set(front) == {'selected_refs', 'input_proof'}, 'RAW manifests')
    refs, proof = front['selected_refs'], front['input_proof']
    ref = refs['rate']
    require(ref['path'] == 'selected/rate.parquet' and
            set(ref) == {'path','schema','sha256','selected_sha256'} and
            re.fullmatch('[a-f0-9]{64}', ref['selected_sha256']) and
            ref['selected_sha256'] == proof['selected_sha256']['rate']
            == proof['inputs']['rate']['selected_rate_sha256'], 'RAW identity')
    return select_raw(pinned(folder, ref['path'], ref['sha256']), ref['schema'])


def metadata118(folder, role, pins):
    from c104_artifacts import canonical
    require(role in ('author','independent'), 'C118 role')
    doc = json.loads(pinned(folder, 'provenance.json', pins[0]), object_pairs_hook=unique)
    origin = doc['provenance']
    require(origin['role'] == role and origin['round'] == 'C118' and
            digest(canonical(origin).encode()) == doc['provenance_sha256'], 'C118 provenance')
    log = pinned(folder, 'lifecycle.jsonl', pins[1])
    rows = (json.loads(row, object_pairs_hook=unique) for row in log.splitlines())
    pair = [e for e in rows if e.get('name') == POLICY]
    require([e['status'] for e in pair] == ['START','SUCCESS'], 'C118 selection')
    first, last = pair
    identity = ('name','run_id','strategy','attempt_id','provenance_sha256')
    require(all(first[k] == last[k] for k in identity) and first['strategy'] == 'S5' and
            all(first[k] == doc[k] for k in ('run_id','provenance_sha256')) and
            re.fullmatch('[a-f0-9]{32}', first['attempt_id']), 'C118 identity')
    directory = CAMPAIGN + '_' + first['attempt_id']
    require(last['manifest'] == directory+'/manifest.json', 'C118 path')
    start = (canonical(first)+'\n').encode()
    require(pinned(folder, directory+'/START.json', digest(start)) == start, 'C118 START')
    raw = pinned(folder, last['manifest'], last['manifest_sha256'])
    names = ('rate_view_id','rate_view_proof','rate_evidence_schema')
    values = project(raw, [(k,) for k in identity] +
                     [('views','primary','metadata',k) for k in names] +
                     [('views','primary','artifacts','c105_'+k) for k in KEYS])
    require(all(values[k] == last[k] for k in identity) and
            set(values['rate_evidence_schema']) == set(KEYS), 'C118 selected metadata')
    artifacts = {'c105_'+k:values['c105_'+k] for k in KEYS}
    require(all(item['path'] == f'{directory}/primary/{key}.parquet'
                for key, item in artifacts.items()), 'C118 artifact paths')
    return origin, dict(artifacts=artifacts, metadata={k:values[k] for k in names})


def restore(folder, aux, reference, role, pins1734, pins118):
    """Call only after external authorization, pinned inputs and durable BOOT."""
    bind()
    expected, evidence = metadata118(reference, role, pins118)
    raw = raw1734(aux, pins1734)
    require(raw.iat[0] == 5.50/100., 'documented starting rate')
    nominal = verify_rates(raw, expected, evidence)
    sources = aux1734(aux, pins1734)
    selected = Selected(prices(folder), sources['dividends'], sources['index_days'],
                        sources['index_bars'], nominal, raw)
    views = assemble(selected)
    actual = fingerprints(views)
    compare_input_proofs(actual, expected)
    return views, actual
