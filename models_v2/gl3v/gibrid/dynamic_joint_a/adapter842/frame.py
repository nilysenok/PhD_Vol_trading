"""KEYs independent of RV validity; values decoded only before a requested barrier."""
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
from .keys import NAMES,ENDS,INVALID_KEY


@dataclass(frozen=True)
class Mark:
    day: int
    index: int
    status: str
    value: float

    @property
    def domain_failure(self):return self.status.endswith('_DOMAIN_FAILURE')

    def payload(self):
        return self.index,('POSITIVE' if self.status=='POSITIVE' else 'INVALID' if self.status=='KNOWN_IRAO_INVALID'
                          else 'ZERO' if self.status=='ZERO_DOMAIN_FAILURE' else 'MISSING'),self.value

    def identity(self):return (self.day,self.index,self.status,float(self.value).hex())


class SourceDomainError(ValueError):
    def __init__(self,marks):
        super().__init__('842_SOURCE_DOMAIN_FAILURE');self.marks=tuple(marks)


class SourceFrame:
    """Frame is an explicit argument; endpoint claims AS_STORED only."""
    def __init__(self,frame,endpoint):
        if endpoint not in ENDS.values():raise ValueError('842_DEV_ENDPOINT_ONLY')
        if not {'date','ticker','rv'}<=set(frame.columns):raise ValueError('842_RAW_FIELDS')
        keys=[];lookup={};end=int(np.datetime64(endpoint,'D').astype(int))
        for position,(stamp,name) in enumerate(frame[['date','ticker']].itertuples(index=False,name=None)):
            t=pd.Timestamp(stamp)
            if pd.isna(t) or t.tzinfo is not None or t!=t.normalize() or name not in NAMES:
                raise ValueError('842_RAW_KEY_SCHEMA')
            d=int(np.datetime64(t.date(),'D').astype(int));i=NAMES.index(name)
            if d>end or (d,i) in lookup:raise ValueError('842_KEY_DUPLICATE_OR_ENDPOINT')
            lookup[d,i]=position;keys.append((d,i))
        self.frame=frame[['date','ticker','rv']].copy(deep=True);self.endpoint=end;self.positions=lookup;self.keys=tuple(sorted(keys))
        groups={}
        for d,i in self.keys:groups.setdefault(d,[]).append(i)
        self.days=tuple(groups);self.by_day={d:tuple(v) for d,v in groups.items()}

    def marks(self,d,strict=True):
        rows=[]
        for i in self.by_day.get(d,()):
            try:value=float(self.frame['rv'].iloc[self.positions[d,i]])
            except (TypeError,ValueError,OverflowError):value=float('nan')
            if not math.isfinite(value):status='NONFINITE_DOMAIN_FAILURE'
            elif value==0:status='ZERO_DOMAIN_FAILURE'
            elif value<0:status='NEGATIVE_DOMAIN_FAILURE'
            elif (d,i)==INVALID_KEY:status='KNOWN_IRAO_INVALID'
            else:status='POSITIVE'
            rows.append(Mark(d,i,status,value))
        if strict and any(row.domain_failure for row in rows):raise SourceDomainError(rows)
        return tuple(rows)
