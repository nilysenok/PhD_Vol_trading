"""Independent production-router code/typed-clock fixtures; actual reads absent."""
from pathlib import Path
from hashlib import sha256
from datetime import date,datetime,timedelta
from dataclasses import replace
from unittest.mock import patch
import json,socket,sys
from ..civil_provider_production_runtime import check as P,pure as primary
from ..civil_provider_production_runtime.clock import Barrier,Kind,Policy
from ..civil_provider_production_runtime.source import packet,Queue,Manifest
from ..civil_provider_production_runtime.provider import Provider
from ..civil_provider_production_runtime.engine import Stop,MOSCOW
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3];DOC=HERE.parent/'civil_provider_production_runtime'

def denied(fn):
    try:fn()
    except Stop:return
    raise AssertionError('unsafe typed producer accepted')

def check():
    names=tuple('PURE_'+str(i) for i in range(17));universe=sha256(json.dumps(names,separators=(',',':')).encode()).hexdigest();snapshot='a'*64
    def setup(rows,policy=Policy.DATED):
        manifest=Manifest(names,snapshot,policy,{(p.receipt.day,p.receipt.name):p.receipt.body_sha256 for p in rows})
        return Provider('full',names,universe,manifest,date(2014,1,1)),Queue(rows)
    def sealed(provider,requests):
        for r in requests:provider.engine.seal(r,2.,dict(feature='1'*64,state='2'*64,source='3'*64,parameter='4'*64),False)
    with patch.object(socket.socket,'connect',side_effect=AssertionError('no network')) as network:
        day=date(2015,1,1);prior=day-timedelta(days=1);fit=Barrier(Kind.FIT00,day);issue=Barrier(Kind.ISSUE09,day)
        dated=packet(prior,names[0],0.,.1,'v1',snapshot);p,q=setup([dated]);p.advance(fit,q);fitview=p.past(fit).copy();requests=p.advance(issue,q);issueview=p.past(issue)
        assert fitview.equals(issueview) and [r['kind'] for r in p.audit]==['FIT00','ISSUE09']
        assert p.audit[0]['cut_utc']!=p.audit[1]['cut_utc'];sealed(p,requests)
        late=packet(prior,names[0],0.,.1,'v1',snapshot,Policy.RECEIPT,datetime(2015,1,1,2,tzinfo=MOSCOW));p,q=setup([late],Policy.RECEIPT)
        p.advance(fit,q);assert p.past(fit).empty;requests=p.advance(issue,q);assert len(p.past(issue))==1;sealed(p,requests)
        denied(lambda:q.before(fit))
        wrong=replace(dated,jump=.2);denied(wrong.verify)
        wrong=replace(dated,receipt=replace(dated.receipt,available_from=late.receipt.available_from));denied(wrong.verify)
        denied(lambda:packet(prior,names[0],1.,0.,'v1',snapshot,Policy.RECEIPT,datetime(2015,1,1,2)))
        p,q=setup([dated]);denied(lambda:p.advance(Barrier(Kind.FIT00,date(2015,1,2)),q))
        denied(lambda:p.advance(fit,q))  # Earlier STOP remains absorbing.
        original=packet(prior,names[0],1.,.1,'v1',snapshot)
        outputs=[]
        for value in (2.,999.):
            future=packet(date(2015,1,2),names[0],value,.2,'v1',snapshot);p,q=setup([original,future]);p.advance(fit,q);outputs.append(p.past(fit))
        assert outputs[0].equals(outputs[1])
        from . import scope_check
        bindings=P.bindings();assert len(bindings)==77
        for relative,expected in bindings.items():assert sha256((ROOT/relative).read_bytes()).hexdigest()==expected
        manifest=json.loads((HERE.parent/'source_closed_forward_origin/civil_provider/ENGINE_MANIFEST.json').read_text())
        for name in ('engine_provider.py','engine_teachers.py','engine_ledger.py'):
            actual=sha256((HERE.parent/'source_closed_forward_origin/civil_provider'/name).read_bytes()).hexdigest();assert actual==manifest['files'][name]['sha256']
        lock=HERE.parent/'own_lj_production/SOURCE_CODE_LOCK.json'
        for row in json.loads(lock.read_text()):assert sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256']
        primary.main();network.assert_not_called()
    result=dict(passed=True,pure_only=True,actual_final_raw_reads=0,actual_forecast_reads=0,actual_Y_reads=0,source_admission=False,final_admission=False,dated_prefix_coverage_guard=True,typed_FIT00_ISSUE09=True,logical_DATED_before00=True,observed02_excluded_from_fit=True,raw_zero_PRESENT=True,jump_body_bound=True,future_prefix_invariant=True,bindings=77,code_digest=sha256(json.dumps(bindings,sort_keys=True).encode()).hexdigest(),source_sha256=bindings,passport_sha256=sha256((DOC/'PASPORT.md').read_bytes()).hexdigest())
    target=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:target.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent typed production router preparation, bindings77, actualreads0')

if __name__=='__main__':check()
