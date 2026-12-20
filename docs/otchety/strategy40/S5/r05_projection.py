"""Read selected inputs only. No history launcher, registries or strategy imports."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat

import pandas as pd
import pyarrow.parquet as pq

from r05_adapter import (END, LIMIT, PAPERS, START, BARS, Selected, assemble, bind,
                         check_prices, compare_input_proofs, fingerprints, require)

POLICY = 'C118:S5-1'
CAMPAIGN = 'id_' + POLICY.encode().hex()
NOMINAL = 'rate_base_nominal'
TABLE = 'c105_' + NOMINAL
AUX = ('dividends', 'index_days', 'index_bars')
FIELDS = ('selected_sources', 'full_market', 'standard_market', 'original_standard_market',
          'candidate_raw_digest', 'rate_view')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), 'duplicate JSON key')
    return result


@contextmanager
def locked(base, relative):
    """Walk relative components by descriptor. No symlink hops or changed identity."""
    path = Path(relative)
    require(path.parts and '..' not in path.parts and not path.is_absolute()
            and str(path) == relative and base.is_absolute() and base.resolve(strict=True) == base,
            'unsafe path')
    flags = os.O_RDONLY | os.O_NOFOLLOW
    directory = os.open(base, flags | os.O_DIRECTORY)
    try:
        for name in path.parts[:-1]:
            child = os.open(name, flags | os.O_DIRECTORY, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open(path.name, flags | os.O_NONBLOCK, dir_fd=directory)
        with os.fdopen(fd, 'rb') as stream:
            def identity(s):
                require(stat.S_ISREG(s.st_mode) and s.st_nlink == 1, 'nonregular or linked input')
                return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns
            before = identity(os.fstat(fd))
            yield stream
            target = base / path
            require(target.resolve(strict=True) == target and identity(os.fstat(fd)) == before
                    and identity(target.lstat()) == before, 'input changed during read')
    finally:
        os.close(directory)


def pinned(base, relative, pin):
    require(bool(re.fullmatch('[a-f0-9]{64}', pin)), 'invalid SHA')
    with locked(base, relative) as stream:
        raw = stream.read()
        require(digest(raw) == pin, 'SHA mismatch ' + relative)
    return raw


def prices(folder):
    pieces = []
    for ticker in PAPERS:
        with locked(folder, ticker + '.parquet') as stream:
            raw = pq.read_table(stream, columns=['timestamp', *BARS[2:]],
                                filters=[('timestamp', '>=', START),
                                         ('timestamp', '<', LIMIT)]).to_pandas()
        raw.insert(0, 'ticker', ticker)
        pieces.append(raw.rename(columns={'timestamp': 'vremya'}))
    joined = pd.concat(pieces, ignore_index=True)
    check_prices(joined)
    return joined


def aux1734(base, pins):
    from s5_1734_r_artifacts import digest as selected_digest
    from s5_1734_r_independent_inputs import selected_schema
    front = json.loads(pinned(base, 'inputs.json', pins['inputs']), object_pairs_hook=unique)
    selected = json.loads(pinned(base, 'selected/manifest.json', pins['manifest']), object_pairs_hook=unique)
    require(front == selected and set(front) == {'selected_refs', 'input_proof'}, 'R1734 manifests')
    refs, proof = front['selected_refs'], front['input_proof']
    names = {*(f'M10_{paper}' for paper in PAPERS), *AUX, 'rate', 'goals'}
    require(set(refs) == names and set(proof) == {'inputs', 'selected_sha256', 'market_sha256'}
            and re.fullmatch('[a-f0-9]{64}', proof['market_sha256'])
            and proof['selected_sha256'] == {n: refs[n]['selected_sha256'] for n in names - {'goals'}},
            'R1734 reference binding')
    result = {}
    for key in AUX:
        r = refs[key]
        require(r['path'] == f'selected/{key}.parquet', 'R1734 path')
        raw = pinned(base, r['path'], r['sha256'])
        value = pd.read_parquet(io.BytesIO(raw))
        if key != 'dividends':
            require(list(value) == ['__series_value__'], 'index Series schema')
            value = value.iloc[:, 0].rename(r['schema']['name'])
        require(selected_schema(value) == r['schema'] and selected_digest(value) == r['selected_sha256'],
                'R1734 table/schema disagreement')
        result[key] = value
    return result


# The manifest also contains research outputs. Traverse JSON structure in the
# already pinned native canonical encoding, decode only explicitly named leaves.
TOKEN = re.compile(rb'"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^\s{}\[\]:,"]+')


def project(raw, paths):
    wanted = set(paths)
    found = {}
    tokens = iter(TOKEN.finditer(raw))

    def visit(path, token):
        if path in wanted:
            found[path] = json.JSONDecoder(object_pairs_hook=unique).raw_decode(
                raw[token.start():].decode('utf-8'))[0]
        if token[0] == b'{':
            seen = set()
            key = next(tokens)
            while key[0] != b'}':
                require(key[0].startswith(b'"'), 'invalid key')
                name = json.loads(key[0])
                require(name not in seen and next(tokens)[0] == b':', 'duplicate or invalid field')
                seen.add(name)
                visit(path + (name,), next(tokens))
                key = next(tokens)
                if key[0] != b'}':
                    require(key[0] == b',', 'missing separator')
                    key = next(tokens)
        elif token[0] == b'[':
            item = next(tokens)
            while item[0] != b']':
                visit(path + (None,), item)
                item = next(tokens)
                if item[0] != b']':
                    require(item[0] == b',', 'missing separator')
                    item = next(tokens)
    visit((), next(tokens))
    require(next(tokens, None) is None and set(found) == wanted, 'missing metadata')
    return {path[-1]: val for path, val in found.items()}


def nominal118(base, role, pins):
    from c102_provenance import digest as selected_digest
    require(role in ('author', 'independent'), 'role')
    p = pinned(base, 'provenance.json', pins[0])
    log = pinned(base, 'lifecycle.jsonl', pins[1])
    doc = json.loads(p, object_pairs_hook=unique)
    origin = doc['provenance']
    require(origin['round'] == 'C118' and origin['role'] == role, 'provenance identity')
    rows = [json.loads(row, object_pairs_hook=unique) for row in log.splitlines()]
    pair = [r for r in rows if r.get('name') == POLICY]
    require([r['status'] for r in pair] == ['START', 'SUCCESS'], 'C118 completed identity')
    entry = pair[1]
    require(all(r[k] == doc[k] for r in pair for k in ('run_id', 'provenance_sha256'))
            and entry['attempt_id'] == pair[0]['attempt_id']
            and re.fullmatch('[a-f0-9]{32}', entry['attempt_id']), 'C118 lifecycle identity')
    folder = CAMPAIGN + '_' + entry['attempt_id']
    require(entry['manifest'] == folder + '/manifest.json', 'C118 manifest path')
    manifest = pinned(base, entry['manifest'], entry['manifest_sha256'])
    identity = ('name', 'run_id', 'attempt_id', 'strategy', 'provenance_sha256')
    values = project(manifest, [(k,) for k in identity] + [
        ('views', 'primary', 'artifacts', TABLE),
        ('views', 'primary', 'metadata', 'rate_evidence_schema', NOMINAL)])
    require(all(values[k] == entry[k] for k in identity)
            and values['strategy'] == 'S5', 'C118 manifest identity')
    meta, evidence = values[TABLE], values[NOMINAL]
    require(meta['path'] == f'{folder}/primary/{TABLE}.parquet', 'C118 nominal path')
    frame = pd.read_parquet(io.BytesIO(pinned(base, meta['path'], meta['sha256'])))
    require(list(frame) == meta['columns'] == ['date', 'nominal_rate']
            and len(frame) == meta['rows'] and list(map(str, frame.dtypes)) == meta['dtypes'],
            'C118 rate table')
    series = pd.Series(frame.nominal_rate.to_numpy(), name=evidence['name'],
                       index=pd.DatetimeIndex(frame.date).rename(evidence['index_name']))
    require(str(series.dtype) == evidence['dtype'] and selected_digest(series) == evidence['sha256']
            == origin['rate_view']['selected_hashes'][NOMINAL] == origin['selected_sources'][NOMINAL],
            'C118 nominal SHA')
    return series, {k: origin[k] for k in FIELDS}


def reconstruct(folder, aux, reference, role, pins1734, pins118):
    """Caller owns authorization, input pins and durable BOOT, in this job synthetic only."""
    bind()
    index = aux1734(aux, pins1734)
    nominal, expected = nominal118(reference, role, pins118)
    # Independent calendar calculation. The external C118 SHA binds every observation.
    dates = pd.date_range(START, END)
    calendar = nominal.iloc[nominal.index.searchsorted(dates, side='right') - 1].copy()
    require(nominal.index[0] == START, 'missing initial observation')
    calendar.index = dates
    selected = Selected(prices(folder), index['dividends'], index['index_days'],
                        index['index_bars'], nominal, calendar.rename('stavka'))
    views = assemble(selected)
    actual = fingerprints(views)
    compare_input_proofs(actual, expected)
    return views, actual
