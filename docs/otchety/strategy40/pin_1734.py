"""One service receipt for restricted R input metadata. No market readers."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import stat


HERE = Path(__file__).resolve().parent
ARCHIVE = (HERE.parents[3] / 'PhD_Vol_trading_gl3v_diap' /
           'data/run/diap_s5_1734_R_independent_01')
RESULT = '82bfba3f2f15a9ab1677153aacf89447b798269f58f0da37beca51b80aec5def'
CONFIG = 'bfff1cd77503041817b15308be786319a547f95fe5c58a10ebd9dab9dc14210e'


def prefix(digest):
    return ('{"V_permission":false,"actual_calls":22,"config_sha256":"' + CONFIG +
            '","inputs_sha256":"' + digest +
            '","new_hypotheses":0,"not_run":[],"records":').encode('ascii')


def inspect(path, header=None):
    before = path.lstat()
    if (path.resolve(strict=True) != path or not stat.S_ISREG(before.st_mode)
            or before.st_nlink != 1 or before.st_size > 1_048_576):
        raise ValueError('invalid metadata file ' + path.name)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), 'rb') as stream:
        if not os.path.samestat(before, os.fstat(stream.fileno())):
            raise ValueError('metadata changed before read')
        if header is None:
            value = stream.read()
        else:
            if stream.read(len(header)) != header:
                raise ValueError('R22 input binding')
            h = sha256(header)
            for block in iter(lambda: stream.read(65536), b''):
                h.update(block)
            value = h.hexdigest()
    after = path.lstat()
    if (not os.path.samestat(before, after) or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns or path.resolve(strict=True) != path):
        raise ValueError('metadata changed during read')
    return value


def bind(root, expected):
    first = inspect(root / 'inputs.json')
    second = inspect(root / 'selected/manifest.json')
    if first != second or not first.startswith(b'{"input_proof":') or not first.endswith(b'}\n'):
        raise ValueError('input metadata mismatch')
    canonical = sha256(first[:-1]).hexdigest()
    if inspect(root / 'result.json', prefix(canonical)) != expected:
        raise ValueError('R22 digest')
    return dict(inputs_sha256=sha256(first).hexdigest(),
                manifest_sha256=sha256(second).hexdigest(),
                canonical_sha256=canonical, result_sha256=expected)


def receipt(path, root, expected):
    with path.open('x', encoding='utf-8') as out:
        def record(event, **fields):
            entry = dict(time=datetime.now(timezone.utc).isoformat(), event=event,
                         archive=root.name, calls=0, **fields)
            print(json.dumps(entry, sort_keys=True), file=out, flush=True)
            os.fsync(out.fileno())

        record('START', source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
        try:
            values = bind(root, expected)
        except BaseException as exc:
            record('ERROR', error=type(exc).__name__)
            raise
        record('PASS', **values)


if __name__ == '__main__':
    receipt(HERE / 'R_1734_01.jsonl', ARCHIVE, RESULT)
