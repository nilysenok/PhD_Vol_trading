"""One exclusive peer-review receipt. No default startup, input location or trading calls."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from time import perf_counter

from .invariants import require


def packed(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                       allow_nan=False) + '\n').encode()


def put(f, **row):
    event = packed(dict(time=datetime.now(timezone.utc).isoformat(timespec='microseconds'),
                        calls=0, **row))
    require(f.write(event) == len(event), 'incomplete write')
    f.flush()
    os.fsync(f.fileno())


def receipt(path, pins, scope, work):
    """The callback is the first place that may load the granted packet."""
    path = Path(path)
    require(path.resolve() == path.absolute() and path.suffix == '.jsonl', 'journal path')
    require(pins and all(re.fullmatch('[a-f0-9]{64}', x) for x in pins.values()), 'SHA')
    start = perf_counter()
    with path.open('xb') as f:
        put(f, event='START', pins=pins, scope=scope)
        try:
            result = work()
            require(isinstance(result, dict) and result, 'empty report')
            packed(result)
        except BaseException as error:
            message = str(error)[:350] if isinstance(error, (ValueError, AssertionError)) else ''
            put(f, event='STOP', error=type(error).__name__, detail=message,
                elapsed=perf_counter() - start)
            raise
        put(f, event='SUCCESS', result=result, elapsed=perf_counter() - start)
    return sha256(path.read_bytes()).hexdigest()
