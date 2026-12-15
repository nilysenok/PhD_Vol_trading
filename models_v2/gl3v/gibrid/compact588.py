"""Experimental compact-v3. Synthetic v2 compatibility only. One immutable group, no public registration."""
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
from struct import pack

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).absolute().parents[3] / 'data/regen/gl3v_gibrid'
DOCS = Path(__file__).absolute().parents[3] / 'docs/plany/gibrid'
GROUPS = [(period, h) for period in ('full', 'T2019', 'extended') for h in (1, 5, 22)]
KEYS = ('P22', 'P5', 'P63')
XS = ('x1', 'x2', 'x3')
BS = ('b1', 'b2', 'b3')
ORIGINAL = ('ticker', 'date', 'tp', 'rv', 'state', 'H152_P22', 'f_harj')
KEEP = ORIGINAL + ('B',)
CUT = pd.Timestamp('2026-02-03')
NAME = re.compile(r'H([1-9][0-9]*)_(P22|P5|P63)_(full|extended|T2019)_h(1|5|22)\.parquet')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def paths(n, period, h):
    require(type(n) is int and n >= 588 and type(h) is int and h in (1, 5, 22)
            and type(period) is str and period in ('full', 'extended', 'T2019'), 'group')
    root = DATA / f'krug_{n}'
    tag = f'{period}_h{h}'
    return (DATA / 'krug_152' / f'H152_P22_{tag}.parquet',
            root / f'H{n}_group_{tag}.json',
            {key: root / f'H{n}_{key}_{tag}.parquet' for key in KEYS})


@contextmanager
def directory(path):
    """Refuse symlinks in every ancestor, starting at the filesystem root."""
    require(path.is_absolute() and '..' not in path.parts, 'path')
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open('/', flags)
    try:
        for folder in path.parts[1:]:
            child = os.open(folder, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def transfer(path, payload=None):
    """No route originates from a manifest."""
    require(DATA in path.parents or (DOCS in path.parents and path.name == 'STORAGE588.json'), 'path')
    with directory(path.parent) as fd:
        mode = os.O_RDONLY if payload is None else os.O_WRONLY | os.O_CREAT | os.O_EXCL
        leaf = os.open(path.name, mode | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=fd)
        with os.fdopen(leaf, 'rb' if payload is None else 'wb') as stream:
            info = os.fstat(leaf)
            require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'nonregular or linked file')
            if payload is None:
                return stream.read()
            stream.write(payload)
            stream.flush()
            os.fsync(leaf)



def sha(data):
    return hashlib.sha256(data).hexdigest()


def string(value):
    require(type(value) is str, 'non-string value')
    b = value.encode('utf-8')
    return pack('<Q', len(b)) + b


def content(s):
    dtype = str(s.dtype)
    if dtype == 'object':
        return b''.join(map(string, s))
    require(dtype in ('float64', 'int64', 'bool', 'datetime64[ns]'), 'unsupported dtype')
    return s.to_numpy(dtype=s.dtype.newbyteorder('<')).tobytes()


def logical(frame):
    require(frame.index.equals(pd.RangeIndex(len(frame))) and frame.index.name is None, 'index')
    require(frame.columns.is_unique and all(frame.columns), 'columns')
    d = hashlib.sha256(pack('<QQ', len(frame), len(frame.columns)))
    for name, s in frame.items():
        d.update(string(name))
        d.update(string(str(s.dtype)))
        d.update(s.isna().to_numpy(dtype='uint8').tobytes())
        d.update(content(s))
    return d.hexdigest()


def equal(x, y):
    return x.dtype == y.dtype and content(x) == content(y)


def bounds(period):
    lo = '2019-01-01' if period == 'T2019' else '2017-01-01'
    hi = {'T2019': '2019-12-31', 'full': '2025-12-31', 'extended': CUT}[period]
    return [('date', '>=', pd.Timestamp(lo)), ('date', '<=', pd.Timestamp(hi)), ('tp', '<=', CUT)]


def check_dates(frame, period):
    require(len(frame) and frame.columns.is_unique and set(ORIGINAL) <= set(frame), 'physical schema')
    for key in ('date', 'tp'):
        require(str(frame[key].dtype) == 'datetime64[ns]' and frame[key].notna().all()
                and not frame.duplicated(['ticker', key]).any(), 'invalid or duplicate dates')
    require(frame.ticker.map(lambda x: type(x) is str and bool(x)).all(), 'ticker')
    lo, hi, _ = bounds(period)
    require(frame.date.between(lo[2], hi[2]).all() and frame.tp.le(CUT).all()
            and frame.tp.gt(frame.date).all(), 'date limits')


def unpack(data, period):
    file = pq.ParquetFile(io.BytesIO(data))
    frame = pd.read_parquet(io.BytesIO(data), engine='pyarrow', filters=bounds(period))
    require(len(frame) == file.metadata.num_rows, 'out of bounds')
    check_dates(frame, period)
    return frame


def encode(frame, period):
    table = pa.Table.from_pandas(frame, preserve_index=False)
    doubles = []
    for i, (name, s) in enumerate(frame.items()):
        if s.dtype == np.dtype('float64'):
            doubles.append(name)
            # Do not let pandas convert a NaN payload to a Parquet null.
            table = table.set_column(i, name, pa.array(s.to_numpy(), from_pandas=False))
    buf = io.BytesIO()
    pq.write_table(table, buf, compression='zstd', compression_level=9,
                   use_dictionary=[c for c in frame if c not in doubles],
                   use_byte_stream_split=doubles, version='2.6')
    data = buf.getvalue()
    require(logical(unpack(data, period)) == logical(frame), 'physical precision')
    return data


def projection(frame, parent, ref, name, period, h, version):
    require(frame.columns.is_unique and set(ref) <= set(frame), 'anchor projection')
    require(set(KEEP + XS + BS + (name,)) <= set(frame), 'mandatory columns')
    require(not set(('B',) + XS + BS + (name,)).intersection(ref), 'anchor collision')
    require(len(frame) == len(ref) and all(equal(frame[c], ref[c]) for c in ref), 'anchor bits')
    own = [c for c in frame if c.startswith(name.split('_')[0] + '_') and not c.endswith('_k')]
    require(own == [name], 'ambiguous forecast')
    require(frame[name].dtype == np.dtype('float64') and np.isfinite(frame[name]).all()
            and frame[name].gt(0).all(), 'forecast')
    inherited = [c for c in ref if c not in ORIGINAL]
    shared = [] if parent is None or (version, period, h) == (2, 'T2019', 22) else [
        c for c in XS if equal(frame[c], parent[c])]
    fields = dict(columns=list(frame), inherited=inherited, shared_x=shared,
                  logical_sha256=logical(frame))
    return frame.drop(columns=inherited + shared), fields


def header(n, period, h, data, ref, version):
    return dict(version=version, round=n, period=period, h=h, rows=len(ref),
                anchor_sha256=sha(data), files={})


def dumps(meta):
    return json.dumps(meta, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()


def unique(items):
    result = dict(items)
    require(len(items) == len(result), 'duplicate JSON key')
    return result


def write_group(n, period, h, produced):
    anchor, manifest, destinations = paths(n, period, h)
    require(set(produced) == set(KEYS), 'rule set')
    base = transfer(anchor)
    ref = unpack(base, period)
    meta = header(n, period, h, base, ref, 3)
    payloads = {}
    for key in KEYS:
        parent = None if key == 'P22' else produced['P22']
        raw, entry = projection(produced[key], parent, ref, f'H{n}_{key}', period, h, 3)
        payloads[key] = encode(raw, period)
        meta['files'][key] = dict(entry, parquet_sha256=sha(payloads[key]))
    # No replacement or cleanup of any existing output. Publish JSON last.
    for key, path in destinations.items():
        transfer(path, payloads[key])
    transfer(manifest, dumps(meta))
    return sha(dumps(meta))


def identify(path):
    path = Path(path)
    match = NAME.fullmatch(path.name)
    require(match is not None, 'filename')
    num, wanted, period, horizon = match.groups()
    n, h = int(num), int(horizon)
    require(path == paths(n, period, h)[2][wanted], 'noncanonical path')
    return n, period, h, wanted


def read(path, columns=None, manifest_sha256=None, *, version=3):
    n, period, h, wanted = identify(path)
    frames = read_group(n, period, h, manifest_sha256, version=version)
    return frames[wanted] if columns is None else frames[wanted][list(columns)]


def read_group(n, period, h, manifest_sha256=None, *, version=3):
    require(type(version) is int and (version == 3 or
            (version == 2 and n == 588 and DATA.name == 'synthetic588_a')), 'format')
    anchor, manifest, destinations = paths(n, period, h)
    blob = transfer(manifest)
    if manifest_sha256 is not None:
        require(sha(blob) == manifest_sha256, 'manifest digest')
    meta = json.loads(blob, object_pairs_hook=unique)
    require(type(meta) is dict and meta.get('version') == version and
            meta.get('round') == n and meta.get('period') == period and meta.get('h') == h,
            'manifest identity')
    base = transfer(anchor)
    require(sha(base) == meta['anchor_sha256'], 'anchor digest')
    ref = unpack(base, period)
    trusted = header(n, period, h, base, ref, version)
    frames = {}
    for key, location in destinations.items():
        info = meta['files'][key]
        data = transfer(location)
        require(sha(data) == info['parquet_sha256'], 'payload digest')
        raw = unpack(data, period)
        require(len(raw) == len(ref), 'row count')
        inherited = [c for c in ref if c not in ORIGINAL]
        missing = [c for c in XS if c not in raw]
        require(info['shared_x'] == missing and (not missing or key != 'P22'), 'shared fields')
        parts = [raw, ref[inherited]]
        if missing:
            parts.append(frames['P22'][missing])
        union = pd.concat(parts, axis=1, verify_integrity=True)
        order = info['columns']
        require(type(order) is list and len(order) == len(union.columns)
                and set(order) == set(union), 'schema')
        frame = union[order]
        reduced, entry = projection(frame, frames.get('P22'), ref, f'H{n}_{key}', period, h, version)
        require(list(reduced) == list(raw), 'physical order')
        trusted['files'][key] = dict(entry, parquet_sha256=sha(data))
        frames[key] = frame
    require(dumps(trusted) == dumps(meta), 'manifest or logical digest')
    return frames


def index_path(n):
    require(type(n) is int and n >= 588, 'round')
    return DOCS / f'krug_{n}' / 'STORAGE588.json'


def validate_index(n, obj):
    require(type(obj) is dict and set(obj) == {'version', 'round', 'groups'}, 'registry fields')
    require(type(obj['version']) is int and obj['version'] == 3, 'registry version')
    require(type(obj['round']) is int and obj['round'] == n, 'registry round')
    d = obj['groups']
    require(type(d) is dict and set(d) == {f'{p}_h{h}' for p,h in GROUPS}, 'registry keys')
    require(all(type(v) is str and re.fullmatch('[a-f0-9]{64}', v) for v in d.values()), 'SHA')
    require(len(set(d.values())) == len(GROUPS), 'duplicate group')
    return d


def registry(n):
    return validate_index(n, json.loads(transfer(index_path(n)), object_pairs_hook=unique))


def publish(n, groups):
    path = index_path(n)
    obj = dict(version=3, round=n, groups=groups)
    validate_index(n, obj)
    for period, h in GROUPS:
        _, m, _ = paths(n, period, h)
        require(sha(transfer(m)) == groups[f'{period}_h{h}'], 'changed group manifest')
    transfer(path, dumps(obj) + b'\n')


def read_registered(path, columns=None):
    n, period, h, _ = identify(path)
    return read(path, columns, registry(n)[f'{period}_h{h}'])


def guard(n, check, create=False):
    """Check completeness, rejecting paths through links before any enumeration."""
    index = index_path(n)
    expected = set()
    for period, h in GROUPS:
        _, m, dest = paths(n, period, h)
        expected.update(f.name for f in (m, *dest.values()))
    for folder in (index.parent, DATA / f'krug_{n}'):
        if create and not check:
            with directory(folder.parent) as fd:
                try:
                    os.mkdir(folder.name, dir_fd=fd)
                except FileExistsError:
                    pass
        try:
            with directory(folder) as fd:
                entries = set(os.listdir(fd))
        except FileNotFoundError:
            if check:
                raise
            continue
        if folder == index.parent:
            if not check and entries.intersection({index.name, 'REZ.csv'}):
                raise FileExistsError(folder)
        elif check:
            require(entries == expected, 'incomplete or unexpected round contents')
        elif entries:
            raise FileExistsError(folder)
    if check:
        registry(n)
