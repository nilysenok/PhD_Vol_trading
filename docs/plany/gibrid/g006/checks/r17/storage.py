"""Independent immutable output protocol, no implicit historical calls."""
from pathlib import Path
from fractions import Fraction
from dataclasses import asdict,is_dataclass
import gzip,json,hashlib,struct
from numeric import Expression

HERE=Path(__file__).resolve().parent

def encoded(x):
    if isinstance(x,Expression):
        lo,hi=x.bounds(64)
        return dict(value=x.number(),sign=x.sign(),lo=str(lo),hi=str(hi))
    if isinstance(x,Fraction):return str(x)
    if is_dataclass(x):return asdict(x)
    if isinstance(x,set):return sorted(x)
    raise TypeError(type(x).__name__)

def write(path,rows):
    with Path(path).open('xb')as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0)as out:
            for row in rows:
                out.write((json.dumps(row,default=encoded,sort_keys=True,separators=(',',':'))+'\n').encode())

def sha(values):
    h=hashlib.sha256()
    for value in values:h.update(struct.pack('<d',value))
    return h.hexdigest()

def freeze(block,queries,models,out):
    write(out/(block+'_predictions.jsonl.gz'),queries)
    write(out/(block+'_fits.jsonl.gz'),[dict(ticker=k,fit=v)for k,v in models.items()])
    entries=[]
    for kind in ('S','C','mu'):
        for i,k in enumerate(('0','1','E')):
            entries.append(dict(rule=kind+k,rows=len(queries),sha256=sha(r['answer'][kind][i]for r in queries)))
    for rule in ('B','XP','T'):
        entries.append(dict(rule=rule,rows=len(queries),sha256=sha(r[rule]for r in queries)))
    write(out/(block+'_freeze.jsonl.gz'),entries)
    return entries
