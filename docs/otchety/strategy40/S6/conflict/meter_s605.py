"""Preserve original charging. Record the signed change at each probe as extra audit data."""
import base64
import struct
import zlib
from c131_budget import Budget,ensure


def pack(entries):
    data=b"".join(struct.pack("!hq",index,drop) for index,drop in entries)
    return base64.b64encode(zlib.compress(data,9)).decode("ascii")


def summarize(buf,initial,total,last):
    raw=zlib.decompress(base64.b64decode(buf,validate=True))
    records=[]
    observed=0
    free=initial
    for j,(step,change) in enumerate(struct.iter_unpack("!hq",raw)):
        after=free-change
        observed+=max(0,change)
        records.append(dict(probe=j,step=step,change=change,before=free,after=after,observed=observed))
        free=after
    ensure(total==observed and free==last,"volume accounting")
    return dict(encoded=buf,count=len(records),increases=total-(initial-last),
                largest=sorted(records,key=lambda item:-item["change"])[:8])


class Meter(Budget):
    def __init__(self,*args,**kwargs):
        self.steps=[]
        self.index=-1
        super().__init__(*args,**kwargs)

    def _measure(self):
        before=self.last
        after=super()._measure()
        self.steps.append((self.index,before-after))
        return after

    def trace(self):
        return summarize(pack(self.steps),self.initial,self.observed,self.last)
