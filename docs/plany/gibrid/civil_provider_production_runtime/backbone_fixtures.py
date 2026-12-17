"""Artificial two-quarter execution of sealed teacher bank and event router."""
from .fixtures import (date,timedelta,sha256,Policy,Barrier,Kind,make,packet,Sessions,NAMES,SNAPSHOT,stop)

def backbone():
    import numpy as np
    from types import SimpleNamespace
    from .adapter import replay
    dates=[];d=date(2014,12,1)
    while d<=date(2015,6,30):
        if d.weekday()<5:dates.append(d)
        d+=timedelta(days=1)
    rows=[packet(d,n,0. if d==date(2015,1,2) else 2.,0.,'v1',SNAPSHOT) for d in dates for n in NAMES]
    provider,source=make(rows);sessions=Sessions(NAMES,{n:tuple(dates) for n in NAMES},date(2014,1,1),date(2015,6,30),SNAPSHOT)
    fits=[]
    class Mock:
        def __init__(self,branch,prefix,bank,cut):
            fits.append((str(cut),set(bank.closed)))
            self.branch=branch;self.names=bank.names;self.cut=cut;self.seen=0;self.advances=0
            self.state=SimpleNamespace(parameters=np.array([7.]),state=np.array([0.]))
        def issue(self,prefix,origin,block):
            assert (prefix.date.to_numpy('datetime64[D]')<origin).all()
            if len(prefix)>self.seen:self.advances+=1;self.seen=len(prefix)
            self.state.state=np.array([self.advances]);result=[]
            for h in (1,5,22):
                values={k:np.full((1,17),v) for k,v in [('XP',2.),('O',3.),('R',4.),('T0',5.),('L_J',6.)]}
                result.append(dict(branch=np.array(self.branch),names=np.array(self.names),s=np.array([origin]),h=np.array(h),
                    model_cut=np.array(self.cut),state_parameter_cut=np.array(self.cut),originblock=np.array(block),
                    z16=np.ones((1,17,2)),z19=np.ones((1,17,2)),ready16=np.ones((1,17),bool),ready19=np.ones((1,17),bool),**values))
            return result
    saved=[]
    out=replay(provider,source,sessions,lambda p,phase:saved.append((str(p['s'][0]),int(p['h']))),
        blocks=[('2015Q1','teacher'),('2015Q2','teacher')],model_factory=Mock,parameter_digest=lambda m:sha256(m.state.parameters.tobytes()).hexdigest())
    assert len(saved)==181*3 and len(provider.engine.ledger.entries())==181*51
    assert fits==[('2015-01-01',set()),('2015-04-01',{'2015Q1'})]
    april=[r['event'] for r in out['journal'] if r['day']=='2015-04-01']
    assert april==['CLOSE00','FIT00','ISSUE09']
    assert out['journal'][0]['event']=='FIT00' and out['journal'][-1]['event']=='CLOSE00'
    bank=out['bank'];assert bank.closed=={'2015Q1','2015Q2'}
    assert all((entry[4]==.4).all() for entry in bank.history19[1])  # Y/T0, not genericY/LJ
    accepted=out['teachers'].generic.rows()
    assert any(r.key[1]=='2015-01-02' for r in accepted)  # zero origin remains eligible
    assert not any(r.target_day==date(2015,1,2) for r in accepted)  # zero target excluded
    assert not any(r.key[2]=='IRAO' and r.target_day==date(2015,1,20) for r in accepted)
    assert not any(r.key[1] in ('2015-01-03','2015-01-04') for r in accepted)
    assert all(float.fromhex(r.denominator_hex)==6. for r in accepted)
    assert all((r.target_day.month-1)//3==(date.fromisoformat(r.key[1]).month-1)//3 for r in accepted)
    a=provider.engine.ledger.entries()[('full','2015-01-11',NAMES[0],1)]
    b=provider.engine.ledger.entries()[('full','2015-01-12',NAMES[0],1)]
    assert a.state_hash==b.state_hash and a.parameter_hash==b.parameter_hash
    weights=out['teachers'].generic.weights(1);assert all(w>0 for _,w in weights)
    stop(lambda:out['teachers'].close('2015Q1',Barrier(Kind.CLOSE00,date(2015,4,1)),bank))
    key=next(iter(bank.issues));frozen=bank.issues[key][0]['T0'];assert not frozen.flags.writeable
    # The complete DATED source cannot silently lose a native bar.
    incomplete,queue=make(rows[1:]);fit=Barrier(Kind.FIT00,date(2015,1,1))
    incomplete.advance(fit,queue)
    stop(lambda:sessions.verify_prefix(incomplete,fit))

