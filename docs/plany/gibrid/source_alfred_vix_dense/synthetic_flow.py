"""Exact pair path, durability, interruption, budget and typed missingness fixtures."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from decimal import Decimal
import json
from .contract import GateError,IncompleteCollection,MAX_TOTAL,RESERVE,MAX_BODY,key,load_plan
from .storage import Ledger,atomic
from .driver import run as collect
from .fixtures import rows,response,FakeTransport
from .metadata import MetadataArchive
from .reuse import bootstrap

def rejected(fn):
    try:fn()
    except GateError:return
    raise AssertionError('expected fail-closed rejection')

def run():
    with TemporaryDirectory() as tmp:
        base=Path(tmp);r=rows(2);ledger=Ledger(base/'wrong')
        numeric=[]
        def spy(x):numeric.append(x);return Decimal(x)
        def fallback(row,out):
            if row['series']=='VXVCLS':return response(row,'SECRET_NOT_A_NUMBER','VXVCLS_20261216')
            return out
        fake=FakeTransport(fallback,barrier=True)
        rejected(lambda:collect(r,ledger,fake,number=spy))
        assert len(fake.calls)==2 and 'SECRET_NOT_A_NUMBER' not in numeric and fake.maximum==2
        for row in r[:2]:assert ledger.path('results',row).exists()
        assert not any(ledger.path('intents',row).exists() for row in r[2:])
        # Re-running a rejected pair must not retry either worker.
        previous=len(fake.calls);rejected(lambda:collect(r,ledger,fake));assert len(fake.calls)==previous
        public=ledger.path('results',r[0]).read_text()
        assert 'SYNTHETIC_DO_NOT_PUBLISH' not in public and 'Set-Cookie' not in public
        assert 'SYNTHETIC_SECOND_COOKIE' not in public and 'sEt-CoOkIe2' not in public
        assert 'SYNTHETIC_DO_NOT_PUBLISH' in ledger.path('local_headers',r[0]).read_text()
        # A graceful interrupt drains the entire active pair only.
        stop=Event();l=Ledger(base/'interrupt');f=FakeTransport(barrier=True,stop=stop)
        answer=collect(r,l,f,stop=stop)
        assert answer['interrupted'] and len(f.calls)==2
        assert all(l.path('results',x).exists() for x in r[:2])
        assert not any(l.path('intents',x).exists() for x in r[2:])
        # Resume accepts durable completed pair and fetches only untouched next pair.
        resumed=FakeTransport(barrier=True);result=collect(r,l,resumed)
        assert len(resumed.calls)==2 and result['completed_dates']==2
        # Hard interruption leaves a durable intent; resume never repeats it.
        l=Ledger(base/'hard');l.begin(r[0]);f=FakeTransport()
        rejected(lambda:collect(r,l,f));assert len(f.calls)==0
        rejected(lambda:MetadataArchive(l.root,r).state(r[0]['origin'],r[0]['series']))
        # Body-only orphan is also missing collection, never provider NA.
        l=Ledger(base/'orphan');atomic(l.path('bodies',r[0],'csv'),b'not-a-complete-response')
        rejected(lambda:MetadataArchive(l.root,r).state(r[0]['origin'],r[0]['series']))
        l=Ledger(base/'missing');rejected(lambda:MetadataArchive(l.root,r).state(r[0]['origin'],r[0]['series']))
        # An older accepted snapshot cannot substitute for the required next vintage.
        l=Ledger(base/'no-carry');l.begin(r[0]);l.finish(r[0],response(r[0]))
        rejected(lambda:MetadataArchive(l.root,r).state(r[2]['origin'],r[2]['series']))
        # Accepted NA/empty are distinct from an absent download.
        for label,content,expected in [('na','.', 'PROVIDER_NA'),('empty',None,'PROVIDER_EMPTY')]:
            l=Ledger(base/label);x=response(r[0],content or '11')
            if content is None:x['body']=x['body'].split(b'\n')[0]+b'\n'
            l.begin(r[0]);l.finish(r[0],x)
            api=MetadataArchive(l.root,r);state=api.state(r[0]['origin'],r[0]['series'])
            assert state['status']==expected and state['value'] is None
            rejected(lambda:api.model_states())
        # Finite trace inside same snapshot never changes latest-row NA into known.
        l=Ledger(base/'last-na');x=response(r[0]);head=x['body'].split(b'\n')[0]
        x['body']=head+b'\n2000-12-31,11\n2001-01-01,.\n'
        l.begin(r[0]);l.finish(r[0],x);state=MetadataArchive(l.root,r).state(r[0]['origin'],r[0]['series'])
        assert state['status']=='PROVIDER_NA' and state['last_finite_value']=='11' and not state['known']
        class BudgetLedger(Ledger):
            def total_bytes(self):return MAX_TOTAL-RESERVE+1
        l=BudgetLedger(base/'budget');f=FakeTransport()
        rejected(lambda:collect(r,l,f));assert len(f.calls)==0
        l=Ledger(base/'size');f=FakeTransport(lambda row,out:{**out,'body':b'x'*(MAX_BODY+1)})
        rejected(lambda:collect(r,l,f));assert len(f.calls)==2 and l.total_bytes()==2*(MAX_BODY+1)
        # Transport exception always yields a persistent rejected result.
        def broken(row):raise TimeoutError('synthetic')
        l=Ledger(base/'timeout');rejected(lambda:collect(r,l,broken))
        assert all(l.path('results',x).exists() for x in r[:2])
        # Completed content cannot be altered during resume.
        l=Ledger(base/'tamper');f=FakeTransport();collect(rows(1),l,f)
        l.path('bodies',rows(1)[0],'csv').write_bytes(b'tampered')
        rejected(lambda:collect(rows(1),l,f))
        # A whole 26-date chunk is exact, with no more than two workers.
        l=Ledger(base/'chunk');f=FakeTransport(barrier=True);out=collect(rows(26),l,f)
        assert out['completed_chunks']==1 and len(f.calls)==52 and f.maximum==2
        before=len(f.calls);collect(rows(26),l,f);assert len(f.calls)==before
        # Two actual signed source reuses are validated offline in a temporary archive.
        l=Ledger(base/'reuse');plan=load_plan();bootstrap(plan,l)
        assert len(list((l.root/'results').glob('*.json')))==2
        assert all(json.loads(p.read_text())['mode']=='REUSE_VERIFIED_EXACT' for p in (l.root/'results').glob('*.json'))
    return dict(fallback_stopped_before_next_pair=True,per_worker_durability=True,graceful_drain=True,
        hard_inflight_stop=True,no_autoretry=True,missing_not_na=True,total_budget_before_request=True,
        max_workers=2,chunk_dates=26,offline_signed_reuse=2)
