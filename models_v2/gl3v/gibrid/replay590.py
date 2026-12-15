"""Audit the interrupted full run before publishing the cumulative counters."""
import csv
from hashlib import sha256
from io import StringIO
import sys
from .compact588 import DATA,DOCS,paths


def verify_files():
    files = set()
    for h in (1,5,22):
        _,manifest,out = paths(590,'full',h)
        files.update(p.name for p in (manifest,*out.values()))
    evidence = DOCS/'g006/knowledge/initial590.sha256'
    for row in evidence.read_text().splitlines():
        digest,name = row.split('  ')
        files.remove(name)
        for folder in ('initial590_full','krug_590'):
            p = DATA/folder/name
            if p.is_symlink() or p.parent.is_symlink() or sha256(p.read_bytes()).hexdigest()!=digest:
                raise ValueError(p)
    if files:
        raise ValueError(files)


def register():
    verify_files()
    src = DOCS/'krug_590/POPYTKI_k590.csv'
    with src.open() as f:
        rows = list(csv.DictReader(f))
    out = StringIO()
    writer = csv.writer(out,lineterminator='\n')
    writer.writerow('round period rule h value attempts pair_full number_full'.split())
    expected = {(period,f'H590_P{k}',h) for k in (5,22,63) for h in (1,5,22)
                for period in ('full','full_bez2022')}
    for row in rows:
        period,rule,h = row['period'],row['pravilo'],int(row['gorizont'])
        if period in ('full','full_bez2022'):
            expected.remove((period,rule,h))
            writer.writerow(['590-initial',period,rule,h,row['m17'],1,
                             int(period=='full' and h==1),int(period=='full')])
    if expected:
        raise ValueError(expected)
    return out.getvalue()


if __name__=='__main__':
    dest = DOCS/'g006/knowledge/REPLAY_590.csv'
    raw = register()
    if '--check' in sys.argv:
        if raw.encode()!=dest.read_bytes():
            raise ValueError(dest)
    else:
        with dest.open('x') as out:
            out.write(raw)
    print('12 file pairs SHA-256 PASS, 18 attempts, 3/9 repeated full readings')
