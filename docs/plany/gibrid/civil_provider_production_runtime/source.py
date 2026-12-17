"""Concrete immutable packets and queue; no filesystem or scientific fitting."""
from dataclasses import dataclass,asdict
from datetime import date,datetime,time
from hashlib import sha256
from math import isfinite
from .clock import Policy
from .engine import BarReceipt,Stop,utc,opaque,canonical,MOSCOW

@dataclass(frozen=True)
class Packet:
    receipt:BarReceipt
    jump:float
    snapshot_sha256:str
    policy:Policy
    def verify(self):
        r=self.receipt;opaque(self.snapshot_sha256);opaque(r.body_sha256);utc(r.available_from)
        if not isinstance(self.policy,Policy) or not isfinite(r.value) or r.value<0 or not isfinite(self.jump):raise Stop('STOP_BAR_JUMP_POLICY')
        expected=sha256(canonical((str(r.day),r.name,float(r.value).hex(),float(self.jump).hex(),r.version,self.snapshot_sha256))).hexdigest()
        if expected!=r.body_sha256:raise Stop('STOP_RV_JUMP_BODY_BINDING')
        if self.policy==Policy.DATED and utc(r.available_from)!=utc(datetime.combine(r.day,time.max,MOSCOW)):
            raise Stop('STOP_DATED_BEFORE00_LOGICAL_CLOCK')
        return self

def packet(day,name,rv,jump,version,snapshot,policy=Policy.DATED,known_at=None):
    opaque(snapshot)
    if policy==Policy.DATED:
        if known_at is not None:raise Stop('STOP_DATED_NOT_OBSERVED_CLOCK')
        known_at=datetime.combine(day,time.max,MOSCOW)
    elif policy!=Policy.RECEIPT or known_at is None:raise Stop('STOP_OBSERVED_CLOCK_REQUIRED')
    body=sha256(canonical((str(day),name,float(rv).hex(),float(jump).hex(),version,snapshot))).hexdigest()
    return Packet(BarReceipt(day,name,float(rv),version,body,known_at),float(jump),snapshot,policy).verify()

class Queue:
    """In-memory versioned source; actual file-reader admission is deliberately external."""
    def __init__(self,packets):
        self._rows=tuple(sorted((p.verify() for p in packets),key=lambda p:(utc(p.receipt.available_from),p.receipt.name,p.receipt.day)))
        self._index=0;self._cut=None
    def before(self,barrier):
        if self._cut is not None and barrier.receipt_cut_utc<self._cut:raise Stop('STOP_SOURCE_CLOCK_REWIND')
        self._cut=barrier.receipt_cut_utc;out=[]
        while self._index<len(self._rows) and utc(self._rows[self._index].receipt.available_from)<self._cut:
            out.append(self._rows[self._index]);self._index+=1
        return tuple(out)

class Manifest:
    """Signed-purpose input metadata; this object itself grants no final read."""
    def __init__(self,names,snapshot,policy,row_hashes):
        from types import MappingProxyType
        opaque(snapshot)
        if not isinstance(policy,Policy):raise Stop('STOP_MANIFEST_POLICY')
        self.names=tuple(names);self.snapshot=snapshot;self.policy=policy
        self.rows=MappingProxyType(dict(row_hashes))
        for (day,name),body in self.rows.items():
            if not isinstance(day,date) or isinstance(day,datetime) or name not in self.names:raise Stop('STOP_MANIFEST_ROW_SCOPE')
            opaque(body)
        self.sha256=self.digest()
    def digest(self):
        return sha256(canonical((self.names,self.snapshot,self.policy.value,[(str(d),n,h) for (d,n),h in sorted(self.rows.items())]))).hexdigest()
    def verify(self,p=None):
        if self.digest()!=self.sha256:raise Stop('STOP_SOURCE_MANIFEST_MUTATION')
        if p is not None:self.check_packet(p)
    def check_packet(self,p):
        p.verify();r=p.receipt
        if p.snapshot_sha256!=self.snapshot or p.policy!=self.policy or self.rows.get((r.day,r.name))!=r.body_sha256:raise Stop('STOP_UNADMITTED_ROW_BODY_VERSION')
