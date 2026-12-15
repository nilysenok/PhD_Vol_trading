"""Audit only the report and card paths designated for the 800-round review."""
import csv
from hashlib import sha256
from pathlib import Path
import io
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def digest(path):
    q = (BASE/path).resolve(strict=True)
    if not q.is_relative_to(BASE) or q.suffix != '.md':
        raise ValueError(path)
    return sha256(q.read_bytes()).hexdigest()


def build(limit):
    if not 700 <= limit <= 800:
        raise ValueError(limit)
    old = (BASE/'review_700/inventory.csv').read_text()
    rows = list(csv.reader(old.splitlines()))
    assert rows[0] == ['round','document','sha256','card','card_sha256']
    assert [int(r[0]) for r in rows[1:]] == list(range(1,701))
    for n, doc, d, card, c in rows[1:]:
        assert digest(doc) == d, doc
        if card:
            assert digest(card) == c, card
    out = io.StringIO()
    out.write(old)
    w = csv.writer(out,lineterminator='\n')
    add = io.StringIO()
    aux = csv.writer(add,lineterminator='\n')
    aux.writerow(['round','role','path','sha256'])
    for n in range(701,limit+1):
        doc = f'deep_{n}/ANALIZ.md'
        card = f'kartochki/K{n+3}_krug{n}.md'
        w.writerow([n,doc,digest(doc),card,digest(card)])
        suffixes=['A','B'] if n==749 else ['']
        for suffix in suffixes:
            verdict=f'proverka/VERDIKT_{n}{suffix}.md'
            aux.writerow([n,'verification',verdict,digest(verdict)])
        for p in sorted((BASE/'kartochki').glob(f'K{n+3}*.md')):
            name = p.relative_to(BASE).as_posix()
            if name!=card and 'krugi' not in name:
                aux.writerow([n,'amendment',name,digest(name)])
    return {'inventory.csv':out.getvalue(),'verification.csv':add.getvalue()}


if __name__ == '__main__':
    if '--prefix' in sys.argv:
        limit = int(sys.argv[sys.argv.index('--prefix')+1])
        build(limit)
        print('checked prefix',limit)
    else:
        for name,value in build(800).items():
            path = HERE/name
            if '--check' in sys.argv:
                assert path.read_text()==value
            else:
                with path.open('x') as f:
                    f.write(value)
