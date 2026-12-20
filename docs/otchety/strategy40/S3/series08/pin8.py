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
    for n,r in enumerate(rows,350):
        assert int(r['round'])==n-349
        memo = json.loads((HERE/f'log{n}.jsonl').read_text().splitlines()[0])
        assert memo['number']==n and memo['event']=='START'
        for name,value in memo['files'].items():
            path = HERE/name
            if name=='RESULTS.csv':
                raw = b''.join(path.read_bytes().splitlines(keepends=True)[:n-349])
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
        if name.endswith('.py'):
            for root in (HERE.parent,HERE.parent/'series02',HERE.parent/'series03',HERE.parent/'series04',HERE.parent/'series05',HERE.parent/'series06',HERE.parent/'series07'):
                if (root/name).exists():
                    raise FileExistsError(root/name)
        with (HERE/name).open('xb') as f:
            f.write(sys.stdin.buffer.read())
