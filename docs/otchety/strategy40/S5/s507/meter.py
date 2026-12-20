"""S5-07 fixtures only. Observe every Budget meter reading without altering its return value."""
from time import monotonic_ns

from s507.storage import Budget,TEMP,ROLES,CAPS,MIB,require
from s507.storage import canonical,digest,packed
from c131_budget import META,SLOT


RESERVE=9472*MIB
FIELDS=('ns','phase','free','fall','observed','estimate','logical','remaining','charge','physical','cause')


def allowance(size,mode):
    CAP=CAPS[mode]
    require(type(size) is int and size>0 and CAP-size-8*MIB>16*MIB,'oracle size')
    return CAP-size-8*MIB


def admission(root,role,limit,reserve,pending,size,mode):
    ROOT=TEMP/('candidate507_'+mode+'_01')
    CAP=CAPS[mode]
    require(role in ROLES and root==ROOT/role and root.resolve()==root and
            limit==allowance(size,mode) and reserve==RESERVE and
            pending==(CAP if role=='author' else 0),'s507 budget')


def cause(free,observed,estimate,remaining,charge,physical,limit,pending):
    needed=remaining+SLOT+2*META
    role=max(observed,estimate)+charge+needed>limit
    volume=free<RESERVE+pending+needed+physical
    return ['PASS','ROLE','VOLUME','BOTH'][int(role)+2*int(volume)]


class Meter(Budget):
    def __init__(self,root,limit,pending,log,reader=None):
        self.events=log
        self.request=None
        self.reader=reader
        super().__init__(root,limit=limit,pending=pending,reserve=RESERVE,meter=self.record)

    def check(self,charge=0,physical=0):
        self.request=charge,physical
        try:
            return super().check(charge,physical)
        finally:
            self.request=None

    def record(self):
        free=self.available() if self.reader is None else self.reader()
        stamp=monotonic_ns()
        phase='INITIAL' if not self.events else 'EMERGENCY' if self.used else 'WRITE_FAILURE'
        fall=max(0,getattr(self,'last',free)-free)
        observed=self.observed+fall
        if self.request is not None:
            phase='CHECK'
            a,b=self.request
            result=cause(free,observed,self.estimate,self.remaining,a,b,self.limit,self.pending)
        else:
            a=b=0
            result='OBSERVE'
        self.events.append([stamp,phase,free,fall,observed,self.estimate,self.logical,
                            self.remaining,a,b,result])
        return free


def replay(report,success):
    """Second evaluation of both admission inequalities, independent of the meter wrapper."""
    mode=report['mode']
    CAP=CAPS[mode]
    data=report['records']
    require(report['fields']==list(FIELDS) and report['sha256']==digest(packed(data))
            and report['reserve']==RESERVE and report['limit']==allowance(report['oracle'],mode)
            and report['pending'] in (0,CAP),'meter binding')
    require(data and data[0][1]=='INITIAL','missing initial sample')
    prev=data[0][2]
    observed=0
    at=-1
    stops=[]
    for j,(ns,phase,free,fall,tally,estimate,logical,remaining,a,b,status) in enumerate(data):
        require(ns>=at and min(free,estimate,logical,remaining,a,b)>=0 and
                phase in ('INITIAL','CHECK','EMERGENCY','WRITE_FAILURE') and
                (j==0)==(phase=='INITIAL'),'measurement format')
        observed+=prev-free if free<prev else 0
        require(fall==max(0,prev-free) and tally==observed,'unexplained free-space change')
        if phase=='CHECK':
            require(not stops,'attempt after stop')
            upper=report['limit']-a-remaining-SLOT-2*META
            lower=report['pending']+report['reserve']+remaining+SLOT+2*META+b
            role=observed>upper or estimate>upper
            volume=free<lower
            expected=('BOTH' if role and volume else 'VOLUME' if volume else 'ROLE' if role else 'PASS')
            require(expected==status,'admission inequality')
            if status!='PASS':
                stops.append(j)
        else:
            require(status=='OBSERVE' and a==b==0,'unrequested admission')
        at,prev=ns,free
    if success:
        require(not stops and len(data)>1 and data[-1][1]=='CHECK' and
                all(x[1]=='CHECK' for x in data[1:]),'unrecorded stop')
    return dict(observed=observed,minimum=min(x[2] for x in data),
                maximum_drop=max(x[3] for x in data),stops=stops,count=len(data))
