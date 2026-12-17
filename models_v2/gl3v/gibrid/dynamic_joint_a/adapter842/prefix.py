"""Immutable past process batches, empirical clock and content-only prefix cache."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import numpy as np
from ..gradient_data import prepare
from ..parameters import readonly
from .keys import START,NAMES,POLICY,day


@dataclass(frozen=True)
class Prefix:
    cut: int
    start: int
    prepared: object
    records: tuple
    counts: np.ndarray
    active: np.ndarray
    location: np.ndarray
    pi: np.ndarray
    key_counts: np.ndarray
    civil_counts: np.ndarray
    status: str
    cache_key: str
    past_digest: str
    config_digest: str
    code_digest: str
    all17_Ni22: bool


def build(source,cut,config_digest,code_digest):
    cut=day(cut);start=int(START.astype(int))
    if cut<=start or cut-1>source.endpoint:raise ValueError('842_FIT_PREFIX_COVERAGE')
    if any(len(x)!=64 or any(c not in '0123456789abcdef' for c in x) for x in (config_digest,code_digest)):
        raise ValueError('842_EXPLICIT_CONFIG_CODE_DIGEST')
    records=[];batches=[];logs=[[] for _ in NAMES];keys=np.zeros((17,7),int)
    civil=np.arange(start,cut);weekday=(civil+3)%7;den=np.bincount(weekday,minlength=7)
    for d,w in zip(civil,weekday):
        marks=source.marks(int(d),strict=False);records.extend(marks)
        for row in marks:
            keys[row.index,w]+=1
            if row.status=='POSITIVE':logs[row.index].append(math.log(row.value))
        batches.append((int(d),[r.payload() for r in marks]))
    counts=np.array([len(v) for v in logs]);active=counts>=22
    c=np.array([math.fsum(v)/len(v) if v else np.nan for v in logs])
    pi=np.divide(keys,den[None,:],out=np.full((17,7),np.nan),where=den[None,:]>0)
    failed=any(r.domain_failure for r in records)
    ready=active.sum()>=9 and np.isfinite(c).all() and np.isfinite(pi).all()
    status='SOURCE_DOMAIN_FAILURE' if failed else 'READY' if ready else 'COLD_NO_FIT'
    raw=json.dumps([r.identity() for r in records],separators=(',',':'),allow_nan=False).encode()
    past=sha256(raw).hexdigest()
    content=dict(cut=cut,start=start,names=NAMES,past_digest=past,policy=POLICY,
                 config_digest=config_digest,code_digest=code_digest)
    cache=sha256(json.dumps(content,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    active.setflags(write=False);counts.setflags(write=False);keys.setflags(write=False);den.setflags(write=False)
    return Prefix(cut,start,prepare(batches,17),tuple(records),counts,active,readonly(c),readonly(pi),keys,den,
                  status,cache,past,config_digest,code_digest,bool(active.all()))
