"""Refuse replacement of a registered file. Recheck all prior START objects before launch."""
from pathlib import Path
import hashlib
import json
import sys
import csv


HERE = Path(__file__).resolve().parent


def create(name,content):
    if Path(name).name!=name or Path(name).suffix not in ('.md','.py','.csv'):
        raise ValueError(name)
    with (HERE/name).open('xb') as handle:
        handle.write(content)


def verify():
    hashes = {}
    count = 0
    history = list(csv.DictReader((HERE/'RESULTS.csv').open()))
    for i,rec in enumerate(history,110):
        if int(rec['round'])!=i-109:
            raise ValueError('registry order')
        first = json.loads((HERE/f'log{i}.jsonl').read_text().splitlines()[0])
        if first['event']!='START' or first['number']!=i:
            raise ValueError(i)
        for key,pin in first['files'].items():
            path = HERE/key
            if key=='RESULTS.csv':
                raw = b''.join(path.read_bytes().splitlines(keepends=True)[:i-109])
                actual = hashlib.sha256(raw).hexdigest()
            else:
                if i==131 and key=='s3pairs.py':
                    path = HERE/'s3pairs131.py'
                if path not in hashes:
                    hashes[path] = hashlib.sha256(path.read_bytes()).hexdigest()
                actual = hashes[path]
            if actual!=pin:
                raise ValueError((i,key,'prior START changed'))
            count += 1
    print('SHA matches',count,'rounds',len(history))


if __name__=='__main__':
    verify()
    if len(sys.argv)>1:
        if len(sys.argv)!=3 or sys.argv[1]!='create':
            raise ValueError('expected create NAME')
        create(sys.argv[2],sys.stdin.buffer.read())
