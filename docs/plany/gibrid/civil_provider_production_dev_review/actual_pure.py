"""Independent clock/hash verifier against real data-free router primitives."""
from datetime import date,timedelta
from hashlib import sha256
from types import SimpleNamespace
import copy,json
import pandas as pd
from .actual_guard import authorize
from .actual_clock import clock,digest,POLICY
from ..civil_provider_production_runtime.source import packet,Queue,Manifest
from ..civil_provider_production_runtime.provider import Provider
from ..civil_provider_production_runtime.sessions import Sessions
from ..civil_provider_production_runtime.clock import Policy,Barrier,Kind


def main():
    try:authorize(SimpleNamespace(actual_root_authorized=False))
    except ValueError as exc:assert str(exc)=='INDEPENDENT_PRODUCTION_DEV_NOT_GRANTED'
    else:raise AssertionError('default entry open')
    names=tuple(f'PURE_{i:02}' for i in range(17));start=date(2014,1,1);stop=date(2015,3,31)
    days=[date(2014,12,20)+timedelta(days=i*3) for i in range(34)]
    rows=[(d,n,1.+i*.01,.01) for i,n in enumerate(names) for d in days if d<=stop]
    frame=pd.DataFrame(rows,columns=['date','ticker','rv','jump']);frame['date']=pd.to_datetime(frame.date)
    snapshot=digest([(str(d),n,rv.hex(),j.hex()) for d,n,rv,j in rows])
    packets=[packet(d,n,rv,j,'S01_DEV_DATED_BAR_V1',snapshot) for d,n,rv,j in rows]
    manifest=Manifest(names,snapshot,Policy.DATED,{(p.receipt.day,p.receipt.name):p.receipt.body_sha256 for p in packets})
    universe=sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest()
    provider=Provider('full',names,universe,manifest,start)
    sessions=Sessions(names,{n:tuple(d for d,t,_,_ in rows if t==n) for n in names},start,stop,snapshot)
    source=Queue(packets);journal=[];day=date(2015,1,1);param='1'*64
    fit=Barrier(Kind.FIT00,day);provider.advance(fit,source)
    journal.append(dict(event='FIT00',day=str(day),block='2015Q1',phase='teacher',parameter_sha256=param))
    while day<=stop:
        event=Barrier(Kind.ISSUE09,day);requests=provider.advance(event,source);sessions.verify_prefix(provider,event)
        for request in requests:provider.engine.seal(request,1.,dict(feature='2'*64,state='3'*64,source=provider.audit[-1]['prefix_sha256'],parameter=param),False)
        journal.append(dict(event='ISSUE09',day=str(day),block='2015Q1',parameter_sha256=param))
        day+=timedelta(days=1)
    final=Barrier(Kind.CLOSE00,day);provider.advance(final,source)
    journal.append(dict(event='CLOSE00',day=str(day),quarter='2015Q1'))
    teacher=dict(quarter='2015Q1',cut_utc=final.receipt_cut_utc.isoformat(),kind='CLOSE00',native_teacher19=0,
        origin_rule='POSITIVE_RECEIPT_NOT_POSITIVE_RV',session_clock_sha256=sessions.sha256)
    audit=dict(policy=POLICY,historical_machine_ingestion_claim=False,barriers=provider.audit,teachers=[teacher],event_order=journal,
        issue_ledger_sha256=provider.engine.ledger.digest(),row_manifest_sha256=manifest.sha256,session_clock_sha256=sessions.sha256)
    out=clock(frame,names,'full',str(stop),audit,{'2015Q1':0});assert out['fit_blocks']==1
    bad=copy.deepcopy(audit);bad['barriers'][1]['prefix_sha256']='0'*64
    try:clock(frame,names,'full',str(stop),bad,{'2015Q1':0})
    except AssertionError:pass
    else:raise AssertionError('bad prefix accepted')
    bad=copy.deepcopy(audit);bad['event_order'][2]['parameter_sha256']='0'*64
    try:clock(frame,names,'full',str(stop),bad,{'2015Q1':0})
    except AssertionError:pass
    else:raise AssertionError('within-block parameter mutation accepted')
    print('PASS independent production DEV dated00/09/sourcehash/session/teacher/order; syntheticonly')


if __name__=='__main__':main()
