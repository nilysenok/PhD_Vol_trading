"""Artificial arrival and immutable-prefix fixtures."""
from .fixtures import (date,datetime,timedelta,replace,Policy,Barrier,Kind,make,packet,Queue,MOSCOW,NAMES,SNAPSHOT,seal_all,stop)

def clocks():
    prior=date(2014,12,31);day=date(2015,1,1)
    observed=packet(prior,NAMES[0],0.,.1,'v1',SNAPSHOT,Policy.RECEIPT,datetime(2015,1,1,2,tzinfo=MOSCOW))
    p,q=make([observed],Policy.RECEIPT)
    fit=Barrier(Kind.FIT00,day);issue=Barrier(Kind.ISSUE09,day)
    p.advance(fit,q);assert p.past(fit).empty
    assert not p.engine.present(prior,NAMES[0],fit.at)
    requests=p.advance(issue,q);assert len(requests)==51 and len(p.past(issue))==1
    assert p.engine.present(prior,NAMES[0],issue.at)  # zero origin is PRESENT
    seal_all(p,requests)
    assert p.audit[0]['prefix_sha256']!=p.audit[1]['prefix_sha256']
    # Midnight-equality excluded from00, included before09.
    equal=packet(prior,NAMES[0],1.,0.,'v1',SNAPSHOT,Policy.RECEIPT,fit.at)
    p,q=make([equal],Policy.RECEIPT);p.advance(fit,q);assert not p.rows(fit)
    seal_all(p,p.advance(issue,q));assert len(p.rows(issue))==1
    # The explicit DATED logical contract has no overnight02 arrivals.
    dated=packet(prior,NAMES[0],1.,0.,'v1',SNAPSHOT)
    p,q=make([dated]);p.advance(fit,q);p.past(fit)
    seal_all(p,p.advance(issue,q));p.past(issue)
    assert p.audit[0]['prefix_sha256']==p.audit[1]['prefix_sha256']
    assert [a['kind'] for a in p.audit]==['FIT00','ISSUE09'] and p.audit[0]['cut_utc']!=p.audit[1]['cut_utc']
    stop(lambda:replace(dated,receipt=replace(dated.receipt,available_from=observed.receipt.available_from)).verify())
    stop(lambda:packet(prior,NAMES[0],1.,0.,'v1',SNAPSHOT,known_at=fit.at))
    stop(lambda:packet(prior,NAMES[0],1.,0.,'v1','z'*64))
    stop(lambda:packet(prior,NAMES[0],1.,0.,'v1',SNAPSHOT,Policy.RECEIPT,datetime(2015,1,1,2)))
    # Future-value changes cannot enter physical fit/issue prefix.
    future1=packet(date(2015,1,2),NAMES[0],2.,0.,'v1',SNAPSHOT)
    future2=packet(date(2015,1,2),NAMES[0],999.,0.,'v1',SNAPSHOT)
    hashes=[]
    for future in (future1,future2):
        x,y=make([dated,future]);x.advance(fit,y);hashes.append(x.prefix_audit(fit)['prefix_sha256'])
    assert hashes[0]==hashes[1]
    # Exact duplicate receipt no new bar; changed immutable body is rejected.
    p,q=make([dated,dated]);p.advance(fit,q);assert len(p.rows(fit))==1
    changed=packet(prior,NAMES[0],3.,0.,'v2',SNAPSHOT)
    stop(lambda:p.advance(issue,Queue([changed])))
    assert len(p.engine._bars)==1



def coverage():
    from .fixtures import Sessions
    dates={n:() for n in NAMES}
    dates[NAMES[0]]=(date(2014,12,31),)
    row=packet(date(2014,12,31),NAMES[0],1.,0.,'v1',SNAPSHOT)
    p,q=make([row]);fit=Barrier(Kind.FIT00,date(2015,1,1));p.advance(fit,q)
    calendar=Sessions(NAMES,dates,date(2014,1,1),date(2014,12,31),SNAPSHOT)
    calendar.verify_prefix(p,fit)
    seal_all(p,p.advance(Barrier(Kind.ISSUE09,date(2015,1,1)),q))
    p.advance(Barrier(Kind.ISSUE09,date(2015,1,2)),q)
    stop(lambda:calendar.verify_prefix(p,Barrier(Kind.ISSUE09,date(2015,1,2))))
    x,y=make([row]);x.advance(fit,y)
    too_short=Sessions(NAMES,dates,date(2014,12,1),date(2015,1,1),SNAPSHOT)
    stop(lambda:too_short.verify_prefix(x,fit))
