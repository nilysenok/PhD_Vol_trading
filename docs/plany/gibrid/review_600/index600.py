"""Append-only catalogue of documents, no data inputs."""
import csv
from hashlib import sha256
from pathlib import Path
import io
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent


def build():
    out = io.StringIO()
    w = csv.writer(out,lineterminator='\n')
    w.writerow(['round','document','sha256','card','card_sha256'])
    with (BASE/'review_500/arch/inventory.csv').open() as p:
        old = {int(r['n']):r['report'] for r in csv.DictReader(p)}
    assert sorted(old)==list(range(1,501))
    def digest(path):
        q = (BASE/path).resolve(strict=True)
        assert q.is_relative_to(BASE) and q.suffix=='.md'
        return sha256(q.read_bytes()).hexdigest()
    for i in range(1,601):
        doc = old[i] if i<=500 else f'deep_{i}/ANALIZ.md'
        card = f'kartochki/K{i+3}_krug{i}.md' if i>500 else ''
        w.writerow([i,doc,digest(doc),card,digest(card) if card else ''])
    return out.getvalue()


if __name__=='__main__':
    s = build()
    path = HERE/'inventory.csv'
    if '--check' in sys.argv:
        assert path.read_text()==s
    else:
        with path.open('x') as p:
            p.write(s)
