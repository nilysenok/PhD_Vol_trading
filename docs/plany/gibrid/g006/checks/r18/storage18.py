"""Small immutable preparation archives, no loss arithmetic."""
from pathlib import Path
from dataclasses import asdict,is_dataclass
from fractions import Fraction as Q
import gzip,json,hashlib
from serialize18 import seal
from coeff18 import record


def encoded(x):
    if isinstance(x,Q):return str(x)
    if is_dataclass(x):return asdict(x)
    raise TypeError(type(x).__name__)


def write(path,rows):
    with Path(path).open('xb')as handle:
        with gzip.GzipFile(filename='',fileobj=handle,mode='wb',mtime=0)as stream:
            for row in rows:stream.write((json.dumps(row,default=encoded,sort_keys=True,separators=(',',':'))+'\n').encode())


def freeze(root,branch,block,queries,models):
    tag=branch+'_'+block
    small=[]
    for r in queries:
        a={k:v for k,v in r['answer'].items()if k!='h'}
        small.append(dict(r,answer=a))
    write(root/(tag+'_predictions.jsonl.gz'),small)
    write(root/(tag+'_fits.jsonl.gz'),[dict(ticker=k,fit=v,coefficients=record(v)[0],coefficient_sha256=record(v)[1])for k,v in models.items()])
    entries=[]
    for kind in ('mu','S','C'):
        for i,k in enumerate(('R','J','E','L')):
            entries.append(seal(branch,block,kind+'_'+k,queries,[r['answer'][kind][i]for r in queries]))
    for k in ('B','XP','T'):entries.append(seal(branch,block,k,queries,[r[k]for r in queries]))
    write(root/(tag+'_freeze.jsonl.gz'),entries)
    return entries


def checksum(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
