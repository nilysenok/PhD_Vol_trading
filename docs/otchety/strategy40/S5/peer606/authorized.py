"""Pure binding checks for a future 39-CSV review. No I/O or activation."""
from dataclasses import dataclass
import csv
from io import StringIO
import json
import re

from .invariants import require,same_keys
from .matrix import digest,pairs
from .packet import decode,Seal
from .record import packed
from .universe import TABLES
from .public_checks import COUNT_HASH,verify_count,validate,SYNTH

@dataclass(frozen=True)
class Bindings:
    version: str
    receipt: str
    lines: int
    count: str=COUNT_HASH
    test: str=SYNTH

    def __post_init__(self):
        require(bool(re.fullmatch('[0-9a-f]{9,40}',self.version)),'source revision')
        require(bool(re.fullmatch('[0-9a-f]{64}',self.receipt)),'source signature')
        require(self.count==COUNT_HASH and self.test==SYNTH,'external binding')
        require(type(self.lines) is int and self.lines>0,'CSV count')


def checked_json(raw,pin):
    require(digest(raw)==pin,'wrong receipt')
    return [json.loads(v,object_pairs_hook=pairs) for v in raw.splitlines()]


def chain(previous,pins,signature):
    a,b=checked_json(previous,signature)
    require(a['event']=='START' and b['event']=='SUCCESS' and a['calls']==b['calls']==0,
            'review of matrix')
    require(a['pins']==pins,'code of matrix')
    result=b['result']
    require(result['rows']==69048 and result['checks']==82952 and
            result['max_error']<2e-12 and result['boundaries']['fractional']==298,
            'synthetic review evidence')
    same_keys(result['files'],TABLES,'matrix signatures')


def pin_files(data,files,rows):
    """Check all signatures before even the first header is inspected."""
    same_keys(files,TABLES,'signed subset')
    same_keys(data,TABLES,'working subset')
    for k,item in files.items():
        raw=data[k]
        require(type(raw) is bytes and digest(raw)==item['sha'],k,'CSV signature')
        require('bytes' not in item or len(raw)==item['bytes'],k,'CSV size')
        require(type(item['rows']) is int and item['rows']>=0,k,'row count')
    require(sum(v['rows'] for v in files.values())==rows,'total rows')


def verified(data,files,rows,expected_columns):
    pin_files(data,files,rows)
    same_keys(expected_columns,TABLES,'authorized header set')
    signatures={}
    for k in TABLES:
        raw=data[k]
        hdr=next(csv.reader(StringIO(raw.decode('utf-8'),newline=''),strict=True))
        require(tuple(hdr)==tuple(expected_columns[k]),k,'header')
        signatures[k]=Seal(files[k]['sha'],files[k]['rows'],tuple(hdr),len(raw))
    return decode(data,signatures)


def inspect_data(data,files,rows,columns,proof):
    verify_count(proof)
    tables=verified(data,files,rows,columns)
    result=validate(tables,proof)
    require(result['rows']==rows and result['original']==digest(packed(tables)),
            'decoded rows')
    require(tables==verified(data,files,rows,columns),'preserved CSV')
    return dict(**result,N=proof['N'],files=files)
