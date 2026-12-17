"""Independent PURE civil-engine API boundary checks; no project data imports."""
from pathlib import Path
from datetime import date
from dataclasses import replace
from unittest.mock import patch
import sys,json,hashlib,ast
BASE=Path(__file__).resolve().parents[1]/'civil_provider'
sys.path.insert(0,str(BASE))
from engine_ledger import IssueLedger,Stop
from engine_provider import CivilProvider
from engine_teachers import TeacherMaterializer
import engine_fixtures as fixture
from engine_fixtures import NAMES,START,END,CUT,CLOCK,HASHES,run,pool,packets

def stopping(fn):
    try:fn()
    except Stop:return
    raise AssertionError('missing typed STOP')

manifest=json.loads((BASE/'ENGINE_MANIFEST.json').read_text())
assert manifest['actual_final_read_allowed'] is False and manifest['historical_values_read']==0
for name,item in manifest['files'].items():
    raw=(BASE/name).read_bytes();assert len(raw)==item['bytes'] and hashlib.sha256(raw).hexdigest()==item['sha256']
for name in ['engine_ledger.py','engine_provider.py','engine_teachers.py']:
    tree=ast.parse((BASE/name).read_text())
    for node in ast.walk(tree):
        if isinstance(node,ast.ImportFrom):assert not node.module.startswith(('models','pandas','numpy','requests'))
        if isinstance(node,ast.Import):assert not any(n.name.startswith(('models','pandas','numpy','requests')) for n in node.names)
# One-pass iterable must either be supported or explicitly rejected, never silently lost.
p=CivilProvider('full',NAMES,START,END);sample=pool()[0]
try:p.open_day(START,(r for r in [sample]))
except Stop:pass
else:assert len(p.snapshot_receipts())==1,'generator silently discarded a positive receipt'
# Presence is evidence of a bar, never a payload sign test.
for value in (0.,-.25):
    proof=CivilProvider('full',NAMES,START,END)
    proof.open_day(START,[replace(sample,value=value)])
    assert proof.present(sample.day,sample.name,CUT) and proof.receipt(sample.day,sample.name).value==value
# Finite inputs can still overflow a ratio; public issue API must not admit an infinite teacher.
original=IssueLedger.record
first={}
def tiny(self,request,denominator,hashes,ready=True,status='OK',issued_at=None):
    if status=='OK' and request.origin==date(2021,3,29) and request.name==NAMES[0] and request.h==1:
        denominator=1e-320;first['key']=request.key
    return original(self,request,denominator,hashes,ready,status,issued_at)
with patch.object(IssueLedger,'record',tiny):provider,source=run()
clock={CLOCK:{(p.request.key,p.target_day.isoformat()) for p in packets(provider,source)}}
t=TeacherMaterializer(provider,clock)
stopping(lambda:t.close((2021,1),CUT,packets(provider,source)))
stopping(provider.snapshot_receipts)  # Failure is absorbing.
# A positive eligible ratio underflow is also STOP, without floor or clipping.
def huge(self,request,denominator,hashes,ready=True,status='OK',issued_at=None):
    return original(self,request,1e308 if status=='OK' else denominator,hashes,ready,status,issued_at)
original_pool=fixture.pool
def tiny_targets(*args,**kwargs):return tuple(replace(r,value=1e-320) for r in original_pool(*args,**kwargs))
with patch.object(IssueLedger,'record',huge),patch.object(fixture,'pool',tiny_targets):provider,source=run()
clock={CLOCK:{(p.request.key,p.target_day.isoformat()) for p in packets(provider,source)}}
t=TeacherMaterializer(provider,clock);stopping(lambda:t.close((2021,1),CUT,packets(provider,source)))
stopping(provider.snapshot_receipts)
# Zero target remains an existing bar/known label and is excluded only by native teacher quality.
with patch.object(fixture,'pool',lambda *args,**kwargs:tuple(replace(r,value=0.) for r in original_pool(*args,**kwargs))):provider,source=run()
clock={CLOCK:{(p.request.key,p.target_day.isoformat()) for p in packets(provider,source)}}
t=TeacherMaterializer(provider,clock);assert not t.close((2021,1),CUT,packets(provider,source))
assert provider.receipt(sample.day,sample.name) is not None
# Default clock is fail-closed; a revision with identical numeric value still fails.
p,source=run();stopping(lambda:TeacherMaterializer(p).close((2021,1),CUT,packets(p,source)))
p=CivilProvider('full',NAMES,START,END);requests=p.open_day(START,[sample]);before=p.ledger.digest()
for request in requests:p.seal(request,1.,HASHES)
sealed=p.ledger.digest()
stopping(lambda:p.open_day(date(2021,3,28),[replace(sample,version='v2')]))
assert p.ledger.digest()==sealed
result={'passed':True,'pure_only':True,'one_pass_arrivals':True,'ratio_overflow_typed_absorbing_STOP':True,'payload_sign_not_presence':True,'zero_target_known_not_trained':True,'ratio_underflow_STOP':True,'default_clock_closed':True,'same_value_revision_STOP':True,'historical_values_read':0,'source_model_imports':0,'manifest_sha256':hashlib.sha256((BASE/'ENGINE_MANIFEST.json').read_bytes()).hexdigest()}
Path(__file__).with_name('engine_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS independent PURE engine boundary/manifest checks')
