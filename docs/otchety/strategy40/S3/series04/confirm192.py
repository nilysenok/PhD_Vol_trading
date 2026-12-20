"""Reproduce the 192B diagnostic finding with a separate trace before the mask read."""
from pathlib import Path
from datetime import datetime,timezone
import os
import hashlib
import json
import sys
import io
import contextlib

HERE = Path(__file__).resolve().parent


def run(out):
    def record(event,**values):
        payload = dict(event=event,utc=datetime.now(timezone.utc).isoformat(),**values)
        print(json.dumps(payload,ensure_ascii=False),file=out,flush=True)
        if out is not sys.stdout:
            os.fsync(out.fileno())
    sources = ['capital4.py','CAP192.md','confirm192.py','out192.json','log192.jsonl',
               'read4.py','audit4.py','../INPUT70.json','../audit70.py','../matrix.py']
    pins = {k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in sources}
    record('START',check='repeat diagnostic 192 ABC',files=pins)
    try:
        from capital4 import audit
        buf=io.StringIO()
        with contextlib.redirect_stdout(buf):
            audit(192)
        text=buf.getvalue()
        assert '2016-08-26' in text and '1.010582011' in text and 'LSRG 1/7' in text
        assert text.rstrip().endswith('| 3 | 3 | 3 |')
        record('COMPLETE',table=text)
    except BaseException as ex:
        record('STOP',message=str(ex),error=type(ex).__name__)
        raise


if __name__=='__main__':
    if '--write' in sys.argv:
        with (HERE/'logCAP192.jsonl').open('x') as out:
            run(out)
    else:
        run(sys.stdout)
