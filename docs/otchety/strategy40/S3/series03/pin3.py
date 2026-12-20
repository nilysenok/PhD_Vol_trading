"""Refuse replacement of existing evidence and recheck all current-plan commitments."""
from pathlib import Path
import hashlib
import csv
import json
import sys

HERE = Path(__file__).resolve().parent


def check():
    cache = {}
    rows = list(csv.DictReader((HERE/'RESULTS.csv').open()))
    for n,r in enumerate(rows,150):
        assert int(r['round'])==n-149
        memo = json.loads((HERE/f'log{n}.jsonl').read_text().splitlines()[0])
        assert memo['number']==n and memo['event']=='START'
        for name,value in memo['files'].items():
            path = HERE/name
            if name=='RESULTS.csv':
                raw = b''.join(path.read_bytes().splitlines(keepends=True)[:n-149])
                observed = hashlib.sha256(raw).hexdigest()
            else:
                if path not in cache:
                    cache[path] = hashlib.sha256(path.read_bytes()).hexdigest()
                observed = cache[path]
            if value!=observed:
                raise ValueError((n,name))
    return len(rows)


if __name__=='__main__':
    check()
    if len(sys.argv)>1:
        name = sys.argv[1]
        assert len(sys.argv)==2 and Path(name).name==name and Path(name).suffix in ('.md','.py','.csv')
        with (HERE/name).open('xb') as f:
            f.write(sys.stdin.buffer.read())
