"""Only R metadata. The free-text columns never enter the output."""
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
HEADER = 'n opisanie_ili_pravilo R_sharpe_ew R1_sharpe_ew R2_sharpe_ew R_dohodnost_pct R_prosadka_pct R_dolya_pribylnyh_dnej_pct'.split()
KEEP = HEADER[2:3]+HEADER[-3:]
REG = '855b464be0a7b043ef1cf9acc30aee61c16602b681806c2769d8a510fbf26dea'
MASK = r'prosmotry_(?:c[0-9]+[a-z0-9_]*|unit_replay_C100_102|r39_author|r39_independent|s5_1734_frozen_R|s5_1734_frozen_R_independent|legacy_check_bound_20261211)_S[56]\.csv'


def digest(b):
    return hashlib.sha256(b).hexdigest()


def exact(path):
    if path.resolve()!=path or not path.is_file():
        raise ValueError('Not a regular local file')
    return path


def parse(stream,reg=False,bad=None):
    rows = csv.reader(stream,strict=True)
    head = next(rows,None)
    if not reg and head!=HEADER:
        return None
    if not head or len(set(head))!=len(head):
        raise ValueError('Header')
    indices = [head.index(s) for s in KEEP]
    counts = {} if reg else {'all':[0,0]}
    for i,r in enumerate(rows,2):
        if not r:
            continue
        if len(r)!=len(head):
            if reg or bad is None:
                raise ValueError('Row size at '+str(i))
            bad.append([i,len(r)])
            counts['all'][0] += 1
            continue
        key = 'all'
        if reg:
            s = r[head.index('strategiya')]
            if s not in ('S5','S6'):
                continue
            k = r[head.index('krug')]
            if not k.isdigit():
                raise ValueError('Round identifier')
            key = k+'/'+s
        a = counts.setdefault(key,[0,0])
        a[0] += 1
        try:
            a[1] += int(all(math.isfinite(float(r[j])) for j in indices))
        except ValueError:
            pass
    return counts if reg else counts['all']


def sources():
    yield from ('state/retro_'+n+'.json' for n in ('detail','check','check_slices'))
    for i in [124,125,126,128]:
        yield f'krugi/c{i}_evidence.json'
        yield f'state/analiz{i}_author_01/analysis.json'
        k = '_02' if i==124 else ''
        for tail in ('','_details'):
            yield f'state/analiz{i}_check{k}{tail}.json'


def unique(pairs):
    mapping = dict(pairs)
    if len(mapping)!=len(pairs):
        raise ValueError('Duplicate key')
    return mapping


def run(log):
    cel = ROOT/'cel'
    reg = exact(cel/'reestr.csv').read_bytes()
    if digest(reg)!=REG:
        raise ValueError('Wrong registry')
    out = dict(csv={},malformed={},unreadable=[],registry=parse(io.StringIO(reg.decode(),newline=''),True),json={})
    for path in sorted(cel.iterdir()):
        if re.fullmatch(MASK,path.name):
            log('READ',name=path.name)
            bad = []
            try:
                with exact(path).open('r',encoding='utf8',newline='') as f:
                    record = parse(f,bad=bad)
            except (csv.Error,UnicodeDecodeError):
                out['unreadable'].append(path.name)
                out['csv'][path.name] = None
                continue
            if bad:
                out['malformed'][path.name] = bad
            out['csv'][path.name] = None if record is None else [digest(path.read_bytes()),*record]
    for name in sources():
        log('READ',name=name)
        raw = exact(ROOT/name).read_bytes()
        obj = json.loads(raw,object_pairs_hook=unique)
        if not isinstance(obj,dict) or not all(re.fullmatch('[a-zA-Z0-9_:./-]+',k) for k in obj):
            raise ValueError('Top level schema')
        out['json'][name] = [digest(raw),len(raw),sorted(obj)]
    return out


def main():
    directory = ROOT/'state/revision_index_author_02'
    directory.mkdir(exist_ok=False)
    with (directory/'journal.jsonl').open('x') as stream:
        def log(status,**details):
            print(json.dumps(dict(status=status,**details)),file=stream,flush=True)
            os.fsync(stream.fileno())
        head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        log('START',head=head,code=digest(Path(__file__).read_bytes()),
            update=digest((ROOT/'kartochki/REVISION_INDEX_02.md').read_bytes()),
            contract=digest((ROOT/'kartochki/REVISION_INDEX.md').read_bytes()))
        try:
            data = run(log)
            result = directory/'index.json'
            with result.open('x') as f:
                json.dump(data,f,sort_keys=True,indent=2)
            log('SUCCESS',sha256=digest(result.read_bytes()))
        except BaseException as e:
            log('ERROR',kind=type(e).__name__)
            raise


if __name__=='__main__':
    main()
