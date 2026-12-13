# coding: utf-8
"""Explicit 8+16 recovery; physical provenance, no fabricated scientific prefix."""
import hashlib,json,re
from pathlib import Path
from types import SimpleNamespace
from collections.abc import Mapping
import numpy as np
import pandas as pd
import cel_grid48 as G
import cel_run48 as RUN
import cel_select48 as PICK
import cel_sel48 as S
import cel_run as R
import cel_run13 as R13
import cel_run9 as R9
import cel_run6 as R6
import cel_unit44 as U
PROTOCOL='51ba66bd0911c74e74acc75a709bc5fd212d0b860206eca8b8b6cce2c132b2de'
VERSION='composite-recovery48-v1'

def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def _read(p):return json.loads(Path(p).read_text())
def _aliases(value):
    if not isinstance(value,dict) or any(not isinstance(k,str) or not Path(k).is_absolute() or not isinstance(v,str) or not v for k,v in value.items()):raise ValueError('recovery48 aliases schema')
    keys=[str(Path(k).resolve()) for k in value]
    if len(keys)!=len(set(keys)):raise ValueError('recovery48 duplicate logical aliases')
    return value

class _AliasContext(Mapping):
    """One validation snapshot, with fresh lookup targets and exit stability fence."""
    def __init__(self,value):
        self._data={};self._keys={};self._bindings={};self._watched=[]
        self.add_defaults(value)

    def __iter__(self):return iter(self._data)
    def __len__(self):return len(self._data)
    def __getitem__(self,key):return self._data[key]

    def add_defaults(self,value):
        if not isinstance(value,dict) or any(not isinstance(k,str) or not Path(k).is_absolute() or not isinstance(v,str) or not v for k,v in value.items()):raise ValueError('recovery48 aliases schema')
        snapshot=tuple(value.items());self._watched.append((value,snapshot))
        for key,destination in snapshot:
            if key in self._data:continue
            canonical=str(Path(key).resolve())
            if canonical in self._keys:raise ValueError('recovery48 duplicate logical aliases')
            self._data[key]=destination;self._keys[canonical]=key;self._bindings[key]=canonical

    def contains_path(self,path):return str(Path(path).resolve()) in self._keys

    def finish(self):
        # No global cache: persistent key/map mutation invalidates this context.
        for source,snapshot in self._watched:
            if tuple(source.items())!=snapshot:raise ValueError('recovery48 alias dictionary changed during validation')
        current=[str(Path(key).resolve()) for key in self._data]
        if current!=[self._bindings[key] for key in self._data] or len(current)!=len(set(current)):raise ValueError('recovery48 alias key binding changed during validation')

def _path(path,aliases):
    p=Path(path);p=p if p.is_absolute() else R.CEL/p
    if isinstance(aliases,_AliasContext):
        key=aliases._keys.get(str(p.resolve()))
        if key is not None:
            p=Path(aliases[key]);p=p if p.is_absolute() else R.CEL/p
        return p.resolve()
    hits=[v for k,v in aliases.items() if Path(k).resolve()==p.resolve()]
    if len(hits)>1:raise ValueError('recovery48 ambiguous path aliases')
    if hits:
        p=Path(hits[0]);p=p if p.is_absolute() else R.CEL/p
    return p.resolve()


def _has_alias(path,aliases):
    if isinstance(aliases,_AliasContext):return aliases.contains_path(path)
    return str(Path(path).resolve()) in {str(Path(key).resolve()) for key in aliases}

def _pin(ref,aliases):
    if not isinstance(ref,dict) or not isinstance(ref.get('path'),str) or not isinstance(ref.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',ref['sha256']):raise ValueError('recovery48 pinned reference schema')
    p=_path(ref['path'],aliases)
    if not p.is_file() or _sha(p)!=ref['sha256']:raise ValueError('recovery48 physical pin mismatch: '+str(p))
    return p

def _manifest(block,field,aliases):return _read(_pin(block[field],aliases))
def _names():return [p.name for p in G.krug48()]

def _native_path(name):
    if name not in _names()+[G.CONTROL]:raise ValueError('recovery48 undeclared native/reference name')
    base=R.CEL.resolve();p=(base/name/'daily.parquet').resolve()
    if not p.is_relative_to(base):raise ValueError('recovery48 native resolve-containment escape')
    return p
def _event_identity(rows):
    if not rows or len({(r['run_id'],r['sourceSHA'],r['inputSHA']) for r in rows})!=1:raise ValueError('recovery48 mixed run/manifest identity')
    r=rows[0];return {k:r[k] for k in ('run_id','sourceSHA','inputSHA')}

def _source_graph(plan,aliases):
    before,after=plan['original'],plan['current'];old=_manifest(before,'source_manifest',aliases);new=_manifest(after,'source_manifest',aliases)
    if old.get('version')!=U.VERSION or new.get('version')!=U.VERSION:raise ValueError('recovery48 source version')
    of,nf=old['files'],new['files']
    for mapping in (of,nf):
        if not isinstance(mapping,dict) or len({str(Path(p).resolve()) for p in mapping})!=len(mapping):raise ValueError('recovery48 source file map')
        for path,h in mapping.items():_pin({'path':path,'sha256':h},aliases)
    oi,ni=Path(before['impl_root']).resolve(),Path(after['impl_root']).resolve()
    def outside(mapping,folder):return {str(Path(p).resolve()):h for p,h in mapping.items() if Path(p).resolve().parent!=folder}
    if outside(of,oi)!=outside(nf,ni):raise ValueError('recovery48 ancestor dependency graph changed')
    om,nm=_manifest(before,'source_files',aliases),_manifest(after,'source_files',aliases)
    for source,files,folder,count in ((om,of,oi,11),(nm,nf,ni,12)):
        rows=source['rows']
        if len(rows)!=count or len({r['path'] for r in rows})!=count:raise ValueError('recovery48 source ownership graph')
        normalized={str(Path(p).resolve()):h for p,h in files.items()}
        for row in rows:
            if Path(row['source']).resolve().parent!=folder or normalized.get(str(Path(row['source']).resolve()))!=row['after']:raise ValueError('recovery48 row not actual source dependency')
    old_rows={Path(x['path']).name:x for x in om['rows']};new_rows={Path(x['path']).name:x for x in nm['rows']}
    for name in ('cel_grid48.py','cel_bd.py','cel_cmdlate.py','cel_sel25.py','cel_vorota.py','cel_wrt.py'):
        if old_rows[name]['after']!=new_rows[name]['after']:raise ValueError('recovery48 A/B signal/routing changed')
    old_text=_pin({'path':old_rows['cel_sel48.py']['source'],'sha256':old_rows['cel_sel48.py']['after']},aliases).read_text()
    new_text=_pin({'path':new_rows['cel_sel48.py']['source'],'sha256':new_rows['cel_sel48.py']['after']},aliases).read_text()
    a,b='float(100*gain/den)','float(100*(gain/den))'
    if old_text.count(a)!=1 or old_text.replace(a,b)!=new_text:raise ValueError('recovery48 signal source not exact authorized RSI repair')
    old_input,new_input=_manifest(before,'input_manifest',aliases),_manifest(after,'input_manifest',aliases)
    keys={'version','mode','market_state_sha256','report_rate_sha256','accepted_svod_sha256'}
    if set(old_input)!=keys or old_input!=new_input or old_input['version']!=U.VERSION or old_input['mode']!=RUN.MODE48:raise ValueError('recovery48 actual bounded input identity changed')
    if any(not isinstance(old_input[k],str) or not re.fullmatch('[0-9a-f]{64}',old_input[k]) for k in keys-{'version','mode'}):raise ValueError('recovery48 input digest schema')

def _original(plan,aliases):
    seal=_manifest(plan['original'],'seal',aliases);names=_names()
    expected={'kind':'ORIGINAL_FAILED48_ENGINEERING_METADATA_SEAL_NOT_RESUME_GO','old_terminal_completed':False,'old_terminal_frozen_at_failure':True,'events':17,'actual_started_events':9,'completed_unique_names':names[:8],'failed_pending_ninth':names[8],'blocked_unit':0,'remaining_order':names[8:],'remaining_declared_names':16,'baseline_attempts':2729,'actual_attempts_after_failure':2738,'attempts_if_remaining16_all_started':2754,'actual_start_events_if_finished':25,'unique_names_if_finished':24}
    for k,v in expected.items():
        if seal.get(k)!=v or type(seal.get(k)) is not type(v):raise ValueError('recovery48 original seal '+k)
    mf=_read(_pin({'path':seal['original_MF_path'],'sha256':seal['original_MF_sha256']},aliases))
    terminal=_read(_pin({'path':seal['old_terminal_path'],'sha256':seal['old_terminal_sha256']},aliases))
    if plan['reference']['sha256']!=mf['control_series_sha256'][G.CONTROL]:raise ValueError('recovery48 reference is not sealed C02 control')
    if _path(plan['reference']['path'],aliases)!=_native_path(G.CONTROL):raise ValueError('recovery48 reference must be contained isolated C02 copy')
    _pin(plan['reference'],aliases)
    if terminal.get('completed') is not False or terminal.get('frozen_before_after_exact') is not True or terminal.get('runtime_manifest_sha256')!=seal['original_MF_sha256']:raise ValueError('recovery48 old failure was overwritten/misrepresented')
    canonical=seal['canonical_before_changes']
    for path,row in canonical.items():
        _pin({'path':row['snapshot'],'sha256':row['sha256']},aliases)
        if type(row.get('was_in_MF50db_frozen')) is not bool:raise ValueError('recovery48 canonical alias flag')
        if row['was_in_MF50db_frozen'] and mf['frozen'].get(path)!=row['sha256']:raise ValueError('recovery48 false historical alias')
    for path,h in mf['frozen'].items():
        target=canonical[path]['snapshot'] if path in canonical and canonical[path]['was_in_MF50db_frozen'] and not _has_alias(path,aliases) else path
        _pin({'path':target,'sha256':h},aliases)
    files=plan['original']['source_files']
    frozen={str(Path(p).resolve()):h for p,h in mf['frozen'].items()}
    if frozen.get(str(Path(files['path']).resolve()))!=files['sha256']:raise ValueError('recovery48 original FILES not frozen by actual MF')
    rows=RUN._ledger_rows48(_pin({'path':seal['ledger_path'],'sha256':seal['ledger_sha256']},aliases).read_text());identity=_event_identity(rows)
    if len(rows)!=17 or [r['point_name'] for r in rows[::2]]!=names[:9] or any(a['status']!='started' or z['status']!='completed' or a['point_name']!=z['point_name'] for a,z in zip(rows[:16:2],rows[1:16:2])) or rows[-1]['status']!='started':raise ValueError('recovery48 original physical9/8/failed9')
    for key,field in (('sourceSHA','source_manifest'),('inputSHA','input_manifest')):
        if identity[key]!=plan['original'][field]['sha256']:raise ValueError('recovery48 original identity '+key)
    if set(seal['saved_native8'])!=set(names[:8]) or set(plan['reused_native'])!=set(names[:8]):raise ValueError('recovery48 must reuse exactly original8')
    for name in names[:8]:
        old=seal['saved_native8'][name];source=_pin(old,aliases)
        if _path(plan['reused_native'][name]['path'],aliases)!=_native_path(name):raise ValueError('recovery48 copied native binding')
        copy=_pin(plan['reused_native'][name],aliases)
        if type(old.get('bytes')) is not int or old['bytes']!=source.stat().st_size or old['sha256']!=plan['reused_native'][name]['sha256'] or source.read_bytes()!=copy.read_bytes():raise ValueError('recovery48 copied native8 differs')
        if copy!=_native_path(name):raise ValueError('recovery48 reuse must load isolated actual destination')
    return seal,identity

def _plan(path,extra_aliases=None):
    indexed=isinstance(extra_aliases,_AliasContext)
    aliases=extra_aliases if indexed else _aliases(extra_aliases or {})
    path=Path(path);p=_path(path,aliases);plan=_read(p)
    if plan.get('version')!='recovery48-plan-v1' or plan.get('protocol_sha256')!=PROTOCOL or plan.get('science_sha256')!=G.SCIENCE_SHA:raise ValueError('recovery48 plan protocol/science')
    if indexed:aliases.add_defaults(plan['aliases'])
    else:
        combined=dict(_aliases(plan['aliases']));combined.update(aliases);aliases=_aliases(combined)
    _original(plan,aliases);_source_graph(plan,aliases);_pin(plan['reference'],aliases)
    return plan,aliases

def validate_plan48(path):
    aliases=_AliasContext({});plan=_plan(path,aliases)[0];aliases.finish();return plan

def _current(rows,plan):
    names=_names()[8:]
    if len(rows)!=32 or [r['point_name'] for r in rows[::2]]!=names or any(a['status']!='started' or z['status'] not in ('completed','blocked_unit') or a['point_name']!=z['point_name'] for a,z in zip(rows[::2],rows[1::2])):raise ValueError('recovery48 actual remaining16 physical terminals required')
    identity=_event_identity(rows)
    for k,f in (('sourceSHA','source_manifest'),('inputSHA','input_manifest')):
        if identity[k]!=plan['current'][f]['sha256']:raise ValueError('recovery48 current identity '+k)
    return identity

def _composite(plan_path,plan,aliases,ledger_path):
    seal,original=_original(plan,aliases);rows=RUN._ledger_rows48(Path(ledger_path).read_text());current=_current(rows,plan)
    if current['run_id']==original['run_id']:raise ValueError('recovery48 new actual run identity required')
    names=_names();done=set(names[:8]);blocked=[]
    for row in rows[1::2]:
        if row['status']=='completed':done.add(row['point_name'])
        else:
            refusal=json.loads(row['reason']);S.validate_refusal48(refusal,True);blocked.append({'name':row['point_name'],'refusal':refusal})
    completed=[n for n in names if n in done];native={}
    for name in completed:
        path=_native_path(name);h=_sha(path)
        if name in names[:8] and h!=seal['saved_native8'][name]['sha256']:raise ValueError('recovery48 reused bytes changed before commit')
        native[name]={'path':str(path),'sha256':h,'origin':'original' if name in names[:8] else 'resumed'}
    for record in blocked:
        if _native_path(record['name']).exists():raise ValueError('recovery48 blocked point has fake native')
    family={f:{'status':'complete' if ok else 'UNKNOWN/unit-incomplete','completed_names':[n for n in completed if n in set(G.family_nodes(f)+[x[:-3] for x in G.family_nodes(f)])],'blocked_names':[x['name'] for x in blocked if x['name'] in set(G.family_nodes(f)+[n[:-3] for n in G.family_nodes(f)])]} for f,ok in RUN.family_complete48(completed).items()}
    failed={**original,'name':names[8]}
    return {'version':VERSION,'completed':True,'declared24':24,'started24':24,'completed_points':len(completed),'valid_rows':len(completed),'completed_names':completed,'blocked_points':blocked,'family_eligibility':family,'science_sha256':G.SCIENCE_SHA,'addendum_sha256':RUN.ADDENDUM_SHA,'actual_started_events':25,'distinct_started_names':names,'original_failed_attempts':[failed],'lineage':{'recovery_plan_path':str(plan_path),'recovery_plan_sha256':_sha(_path(plan_path,aliases)),'original':{'ledger_path':seal['ledger_path'],'ledger_sha256':seal['ledger_sha256'],**original},'current':{'ledger_path':str(ledger_path),'ledger_sha256':_sha(ledger_path),**current},'reused_names':names[:8],'remaining_names':names[8:]},'native_proof':native,'proof_aliases':aliases}

def validate_composite48(outcome,names):
    if not isinstance(outcome,dict) or outcome.get('version')!=VERSION or outcome.get('completed') is not True:raise ValueError('recovery48 composite schema')
    if any(type(outcome.get(k)) is not int for k in ('declared24','started24','completed_points','valid_rows','actual_started_events')):raise ValueError('recovery48 composite counts must be genuine integers')
    aliases=_AliasContext(outcome['proof_aliases']);lineage=outcome['lineage'];plan_path=_pin({'path':lineage['recovery_plan_path'],'sha256':lineage['recovery_plan_sha256']},aliases)
    plan,aliases=_plan(plan_path,aliases);current=lineage['current'];ledger=_pin({'path':current['ledger_path'],'sha256':current['ledger_sha256']},aliases)
    expected=_composite(lineage['recovery_plan_path'],plan,aliases,ledger)
    # Path aliases transport identical proofs; preserve original logical references.
    expected['lineage']['current']['ledger_path']=current['ledger_path']
    if set(outcome['native_proof'])!=set(expected['native_proof']):raise ValueError('recovery48 native proof names')
    for name,record in outcome['native_proof'].items():
        if _path(record['path'],aliases)!=_native_path(name):raise ValueError('recovery48 relocated native must bind exact current name/path')
        _pin(record,aliases)
        expected['native_proof'][name]['path']=record['path']
    aliases.finish()
    if expected!=outcome or list(names)!=expected['completed_names']:raise ValueError('recovery48 composite does not reproduce physical lineage')
    return outcome

def resume_krug48(bundle,rate,previous,control_wr,*,recovery_plan,ledger,series_sink,log=print):
    if not isinstance(ledger,RUN.AttemptLedger48) or not callable(series_sink):raise ValueError('recovery48 actual ledger/single sink required')
    RUN.validate_development48(bundle,rate);plan,aliases=_plan(recovery_plan);seal,old_identity=_original(plan,aliases)
    if ledger.sourceSHA!=plan['current']['source_manifest']['sha256'] or ledger.inputSHA!=plan['current']['input_manifest']['sha256'] or ledger.run_id==old_identity['run_id']:raise ValueError('recovery48 ledger not current source/input/run')
    if ledger.path.exists() and ledger.path.read_text().strip():raise ValueError('recovery48 new ledger must start empty')
    if ledger.path.resolve()!=(R.CEL/'attempts48_resumed.jsonl').resolve():raise ValueError('recovery48 explicit separate scientific ledger16 required')
    if any(p.exists() for p in (RUN.OUTCOMES48,RUN.CENSUS48,RUN.SELECTION48,RUN.VOL48)):raise ValueError('recovery48 exclusive postprocessing outputs required')
    if any((R.CEL/n/'daily.parquet').exists() for n in _names()[8:]):raise ValueError('recovery48 remaining point already has native; no replay')
    ledger.assert_inputs(bundle,rate);reference=R.load_series(_pin(plan['reference'],aliases))[0];rows=[];stats={};orig={}
    for pt in G.krug48()[:8]:
        wc,wn=R.load_series(_pin(plan['reused_native'][pt.name],aliases));RUN.validate_native48(wc,wn)
        row,v,wr=RUN.evaluate_pair48(bundle,rate,pt,wc,wn,reference,num=len(previous)+len(rows)+1);rows.append(row);stats[pt.name]=v;orig[pt.name]=wr
        ledger.assert_inputs(bundle,rate)
    for pt in G.krug48()[8:]:
        ledger.assert_inputs(bundle,rate);ledger.started(pt.name)
        try:wc,wn=R13.wides13(bundle,pt)
        except S.UnitRefusal48 as error:
            S.validate_refusal48(error.record,True);ledger.assert_inputs(bundle,rate);ledger.blocked_unit(pt.name,json.dumps(error.record,sort_keys=True,allow_nan=False));continue
        RUN.validate_native48(wc,wn)
        row,v,wr=RUN.evaluate_pair48(bundle,rate,pt,wc,wn,reference,num=len(previous)+len(rows)+1)
        series_sink(pt,wc,wn);ledger.assert_inputs(bundle,rate);ledger.completed(pt.name)
        rows.append(row);stats[pt.name]=v;orig[pt.name]=wr;log('recovery48 actual remaining completed '+pt.name)
    ledger.assert_inputs(bundle,rate);status=_composite(recovery_plan,plan,aliases,ledger.path);validate_composite48(status,[r['name'] for r in rows])
    census={k:v for k,v in status.items() if k!='completed'};census['status']='TERMINAL_CENSUS_UNFINALIZED'
    with RUN.CENSUS48.open('x') as h:json.dump(census,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
    df=R9.add_kal9(RUN.add_k48(pd.DataFrame(rows),previous)[R6.COLS6],previous)
    duplicates=[n for n,s in stats.items() if s['exact_base_duplicate']];selection=PICK.selection48(df,control_wr,orig,duplicates,outcomes=status)
    with RUN.OUTCOMES48.open('x') as h:json.dump(status,h,sort_keys=True,indent=2,allow_nan=False);h.write('\n')
    return df,stats,selection
