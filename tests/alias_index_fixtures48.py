"""Existing inert public metadata fixture, no R13/model or bar_series call.
Native files contain synthetic zero Wide arrays written directly for unit IO.
"""
import json
from pathlib import Path
from adapter_recovery48 import make_case,module,sha,write_json
SCIENCE='8272049543f3c986f8cf08708beb6675b060df637f50aa419e92ca3b025761bf'
ADDENDUM='df78c8708c963a20a95b83efe56fe26aadafd47457e359b72f2178bf6c371d42'


def complete_metadata(tmp_path,monkeypatch,padding=192):
 c=make_case(tmp_path,monkeypatch);plan=json.loads(c.plan.read_text())
 for i in range(padding):plan['aliases'][str(tmp_path/('unused_absolute_key_'+str(i))) ]='unused_relative_destination_'+str(i)
 write_json(c.plan,plan)
 def no_model(*a,**kw):raise AssertionError('models forbidden in metadata performance probe')
 monkeypatch.setattr(c.RUN.R13,'wides13',no_model);monkeypatch.setattr(c.RUN.R13,'wides_on',no_model);monkeypatch.setattr(c.RUN.M,'bar_series',no_model)
 for point in c.G.krug48()[8:]:
  c.ledger.started(point.name);c.ledger.assert_inputs(c.bundle,c.rate)
  c.RUN.R.save_series(c.out/point.name/'daily.parquet',c.wide(),c.wide())
  c.ledger.completed(point.name)
 old=[json.loads(s) for s in c.old_ledger.read_text().splitlines()];new=[json.loads(s) for s in c.ledger.path.read_text().splitlines()]
 line=dict(recovery_plan_path=str(c.plan),recovery_plan_sha256=sha(c.plan),reused_names=c.names[:8],remaining_names=c.names[8:])
 for phase,rows,path in [('original',old,c.old_ledger),('current',new,c.ledger.path)]:
  line[phase]=dict(ledger_path=str(path),ledger_sha256=sha(path),**{k:rows[0][k] for k in ('run_id','sourceSHA','inputSHA')})
 failed={k:old[-1][k] for k in ('run_id','sourceSHA','inputSHA')};failed['name']=c.names[8]
 families={f:dict(status='complete',completed_names=[p.name for p in c.G.krug48() if p.fam.rstrip('0')==f],blocked_names=[]) for f in ('G48A','G48B','G48C')}
 native={n:dict(path=str(c.out/n/'daily.parquet'),sha256=sha(c.out/n/'daily.parquet'),origin='original' if n in c.names[:8] else 'resumed') for n in c.names}
 out=dict(version='composite-recovery48-v1',completed=True,declared24=24,started24=24,actual_started_events=25,
  distinct_started_names=c.names,original_failed_attempts=[failed],completed_points=24,valid_rows=24,completed_names=c.names,
  blocked_points=[],family_eligibility=families,science_sha256=SCIENCE,addendum_sha256=ADDENDUM,lineage=line,native_proof=native,proof_aliases=plan['aliases'])
 write_json(c.out/'outcomes48.json',out);census={k:v for k,v in out.items() if k!='completed'};census['status']='TERMINAL_CENSUS_UNFINALIZED';write_json(c.out/'terminal_census48.json',census)
 seal=json.loads(Path(plan['original']['seal']['path']).read_text());mf=json.loads(Path(seal['original_MF_path']).read_text())
 sources=[json.loads(Path(plan[p]['source_manifest']['path']).read_text()) for p in ('original','current')]
 files=[json.loads(Path(plan[p]['source_files']['path']).read_text()) for p in ('original','current')]
 # Broad explicit work upper allowance. This is not a copy of implementation calls.
 pins=2*len(mf['frozen'])+sum(len(s['files']) for s in sources)+2*len(seal['canonical_before_changes'])+2*len(native)+sum(len(f['rows']) for f in files)+75
 return c,out,dict(aliases=len(plan['aliases']),pin_units=pins)

from types import SimpleNamespace
def fixture(tmp):
    cel=tmp/'CEL';cel.mkdir();a=cel/'a';b=cel/'b';c=cel/'c'
    for p,text in ((a,'A'),(b,'B'),(c,'C')):p.write_text(text)
    logical=tmp/'logical';logical.mkdir()
    key=logical/'key';key.write_text('logical identity')
    link=logical/'key_symlink';link.symlink_to(key)
    dest=cel/'dest_symlink';dest.symlink_to(a)
    return SimpleNamespace(cel=cel,a=a,b=b,c=c,key=key,link=link,dest=dest)
