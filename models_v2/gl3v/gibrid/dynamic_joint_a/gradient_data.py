"""Immutable once-prepared synthetic likelihood batches; no source loader."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Batch:
    day: int
    indices: np.ndarray
    logs: np.ndarray
    jacobian: float
    typed_keys: tuple


@dataclass(frozen=True)
class Prepared:
    names: int
    batches: tuple
    observation_count: int
    key_count: int
    typed_counts: tuple


def prepare(batches,names):
    if not isinstance(names,int) or names<1:raise ValueError('A_GRADIENT_NAMES')
    rows=[];last=None;counts=dict.fromkeys(('POSITIVE','ZERO','MISSING','INVALID'),0)
    for day,marks in batches:
        if not isinstance(day,int) or (last is not None and day<=last):
            raise ValueError('A_GRADIENT_STRICT_CHRONOLOGICAL_BATCH_REQUIRED')
        last=day;seen=set();indices=[];logs=[];keys=[]
        for index,status,value in marks:
            if not isinstance(index,int) or not 0<=index<names or status not in counts:
                raise ValueError('A_GRADIENT_TYPED_KEY')
            if index in seen:raise ValueError('A_DUPLICATE_RV_RECEIPT')
            seen.add(index);counts[status]+=1;keys.append((index,status))
            if status=='POSITIVE':
                if not math.isfinite(value) or value<=0:raise ValueError('A_POSITIVE_MARK_DOMAIN')
                indices.append(index);logs.append(math.log(value))
        order=np.argsort(indices);ids=np.asarray(indices,dtype=int)[order];values=np.asarray(logs,float)[order]
        ids.setflags(write=False);values.setflags(write=False)
        rows.append(Batch(day,ids,values,math.fsum(logs),tuple(sorted(keys))))
    if not rows:raise ValueError('A_EMPTY_QUALIFIED_DOMAIN')
    return Prepared(names,tuple(rows),counts['POSITIVE'],sum(counts.values()),tuple(counts.items()))
