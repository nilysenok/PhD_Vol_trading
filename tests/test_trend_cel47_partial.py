"""Separate published addendum FIRST cases; old mathematical oracle unchanged."""
from copy import deepcopy
import json
import numpy as np
import pytest
import oracle47 as O
import oracle47_addendum as A
from adapter47 import module

def test_own_addendum_01_unit_valid_same_books_identity_one_fee():
 book=np.array([[.25,.25],[.5,0],[.5,0.]])
 assert np.array_equal(O.combine(book,book),17*book)
 assert O.SCALE==17/3

def test_own_addendum_02_required_unknown_exit_refusal_no_fake_zero():
 proof=dict(kind='needed_unknown_exit',prior_live=True,votes=[False,None,False])
 assert A.genuine_refusal(proof)
 with pytest.raises(O.UnknownHold):O.voter([[True,True,True],[False,None,False]],2,[True,True])

def test_own_addendum_03_A8_B8blocked_C8_rows16():
 e,s,r=A.make_case([n for n in A.DECLARED if A.FAMILY[n]=='G47B']);v=A.terminal_audit(e,s,r)
 assert len(e)==48 and len(s)==len(r)==v['completed_points']==16 and v['blocked_points']==8
 assert v['family_complete']=={'G47A':True,'G47B':False,'G47C':True} and v['family_K']['G47B'] is None

def test_own_addendum_04_one_A_missing_cannot_drop_graph_neighbor():
 name=next(n for n in A.DECLARED if A.FAMILY[n]=='G47A' and n.endswith('+dv'))
 v=A.terminal_audit(*A.make_case([name]))
 assert v['valid_rows']==23 and not v['family_complete']['G47A'] and v['family_K']['G47A'] is None
 assert v['family_complete']['G47B'] and v['family_complete']['G47C']

def test_own_addendum_05_raw_missing_even_with_all_dv_is_unknown():
 name=next(n for n in A.DECLARED if A.FAMILY[n]=='G47A' and not n.endswith('+dv'))
 v=A.terminal_audit(*A.make_case([name]));assert v['valid_rows']==23 and not v['family_complete']['G47A']
 assert 'UNKNOWN' in v['family_eligibility']['G47A']

def test_own_addendum_06_allblocked_stagecomplete_zero_native_rows():
 e,s,r=A.make_case(A.DECLARED);v=A.terminal_audit(e,s,r)
 assert v['engineering_complete'] and len(s)==len(r)==v['valid_rows']==0 and v['blocked_points']==24
 assert all(x is None for x in v['family_K'].values())

def test_own_addendum_07_all24complete_original_golden():
 e,s,r=A.make_case([]);v=A.terminal_audit(e,s,r)
 assert len(e)==48 and s==r==A.DECLARED and v['valid_rows']==24 and all(v['family_complete'].values())


def test_own_addendum_08_foreign_error_after5started_no_final_append():
 e,s,r=A.make_case([]);partial=e[:9]
 with pytest.raises(A.ProtocolError):A.terminal_audit(partial,s[:4],r[:4])
 assert A.attempts_summary([json.dumps(x) for x in partial],[])['exact']==5

@pytest.mark.parametrize('bad',[dict(kind='needed_unknown_exit',prior_live=False,votes=[False,None,False]),dict(kind='needed_unknown_exit',prior_live=True,votes=[True,None,False]),dict(kind='needed_unknown_exit',prior_live=True,votes=[False,None,float('nan')]),dict(kind='held_cross_unit',effective_held=1,left_era=1,right_era=1),dict(kind='save_error'),dict(kind='input_pin'),dict(kind='AssertionError')])
def test_own_addendum_09_label_or_nonunit_failure_not_provenance(bad):
 assert not A.genuine_refusal(bad)
 e,s,r=A.make_case([A.DECLARED[0]]);e[1]['proof']=bad
 with pytest.raises(A.ProtocolError):A.terminal_audit(e,s,r)

@pytest.mark.parametrize('mutant',['before_save','double_save','terminal_without_started','foreign','missing_reason'])
def test_own_addendum_10_metadata_mutants_fail(mutant):
 e,s,r=A.make_case([])
 if mutant=='before_save':e[1]['saved_before_terminal']=False
 elif mutant=='double_save':s.append(s[0])
 elif mutant=='terminal_without_started':e=e[1:]
 elif mutant=='foreign':e[0]['name']='not declared'
 else:
  e,s,r=A.make_case([A.DECLARED[0]]);e[1]['reason']=''
 with pytest.raises(A.ProtocolError):A.terminal_audit(e,s,r)

def test_own_addendum_11_union24_not40_corrupt_exact_unknown_lowerbound():
 e,s,r=A.make_case([n for n in A.DECLARED if A.FAMILY[n]=='G47B']);lines=[json.dumps(x) for x in e]
 assert A.attempts_summary(lines,r)=={'exact':24,'lower_bound':24}
 assert A.attempts_summary(lines+['BROKEN JSON'],r)=={'exact':None,'lower_bound':24}

def test_own_addendum_12_immutable_science_targets_nominal_controls():
 expected=dict(science='239d6678a8f4b6dc0b587de113c1f33c761d6b9b9e71455e136b4ea5c055f6d2',names=A.DECLARED,scale=17/3,controls=[O.C02,O.S3H],targets=(.92,14.8,-28,52.2))
 A.immutable_contract(deepcopy(expected),expected)
 for key,value in [('scale',17/6),('science','changed'),('names',A.DECLARED[:-1]),('targets',(.92,14.8,-28,50))]:
  bad=deepcopy(expected);bad[key]=value
  with pytest.raises(A.ProtocolError):A.immutable_contract(bad,expected)

# Production adapters below were written only after ADDENDUM_FIRST_FINAL2182379.
# These run only under the parent's explicit synthetic-GO, with no price loader.
def runtime_census(tmp_path,monkeypatch,blocked):
 from test_trend_cel47_storage import context
 RUN=module('cel_run47');S=module('cel_sel47');G=module('cel_grid47')
 bundle,rate,ledger=context(RUN,tmp_path,'partial47')
 monkeypatch.setattr(RUN.R,'CEL',tmp_path)
 monkeypatch.setattr(RUN,'CENSUS47',tmp_path/'terminal_census47.json')
 monkeypatch.setattr(RUN,'OUTCOMES47',tmp_path/'outcomes47.json')
 with pytest.raises(O.UnknownHold):O.voter([[True,True,True],[False,None,False]],2,[True,True])
 # Independent truth proves this is a needed exit; not just a label.
 with pytest.raises(S.UnitRefusal47) as fault:S.vote_phase(np.array([[1,1,1],[0,-1,0]]),2)
 proof=deepcopy(fault.value.record)
 proof['evidence'].update(ticker='IRAO',decision_key=100,decision_day='2015-01-21')
 proof=S.validate_refusal47(proof,require_context=True)
 names=[p.name for p in G.krug47()];saves=[]
 for name in names:
  ledger.started(name)
  if name in blocked:ledger.blocked_unit(name,json.dumps(proof,sort_keys=True))
  else:
   saves.append(name);ledger.completed(name)
 out=RUN.outcomes47(ledger)
 census=deepcopy(out);census.pop('completed',None);census['status']='TERMINAL_CENSUS_UNFINALIZED'
 RUN.CENSUS47.write_text(json.dumps(census,allow_nan=False))
 (tmp_path/'attempts47.jsonl').write_bytes(ledger.path.read_bytes())
 return RUN,G,ledger,out,saves

@pytest.mark.parametrize('which',['B8','one_dv','one_raw','all','none'])
def test_runtime_partial_physical_census_exact_family8_and_union(tmp_path,monkeypatch,which):
 blocked=([n for n in A.DECLARED if A.FAMILY[n]=='G47B'] if which=='B8' else
 [next(n for n in A.DECLARED if A.FAMILY[n]=='G47A' and n.endswith('+dv'))] if which=='one_dv' else
 [next(n for n in A.DECLARED if A.FAMILY[n]=='G47A' and not n.endswith('+dv'))] if which=='one_raw' else
 A.DECLARED if which=='all' else [])
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,blocked)
 assert out['declared24']==out['started24']==24
 assert out['completed_points']==out['valid_rows']==len(saves)==24-len(blocked)
 assert out['completed_names']==saves
 assert [p['name'] for p in out['blocked_points']]==[n for n in A.DECLARED if n in blocked]
 assert RUN.attempt_count47(ledger.path,registry_names=saves)==24
 expected={fam:not any(A.FAMILY[n]==fam for n in blocked) for fam in O.SPECS}
 assert RUN.family_complete47(saves)==expected
 for fam,complete in expected.items():
  assert out['family_eligibility'][fam]['status']==('complete' if complete else 'UNKNOWN/unit-incomplete')
 RUN.validate_outcomes47(out,saves,ledger_path=ledger.path)

@pytest.mark.parametrize('mutation',['sha','started','completed','proof','boolean'])
def test_runtime_census_mutants_fail_physical_validation(tmp_path,monkeypatch,mutation):
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,[A.DECLARED[0]])
 bad=deepcopy(out)
 if mutation=='sha':bad['ledger_sha256']='0'*64
 elif mutation=='started':bad['started24']=23
 elif mutation=='completed':bad['completed_names']=saves[:-1]
 elif mutation=='boolean':bad['completed']=float('nan')
 else:bad['blocked_points'][0]['refusal']['evidence']['was_holding']=False
 with pytest.raises((ValueError,TypeError,KeyError)):
  RUN.validate_outcomes47(bad,saves,ledger_path=ledger.path)


def test_runtime_partial_requires_physical_outcomes_not_missing_neighbor_deletion():
 from test_trend_cel47_grid_select import rows
 G=module('cel_grid47');PICK=module('cel_select47');df=rows(G).iloc[1:].copy()
 with pytest.raises(ValueError):PICK.selection47(df,51.882352941176474,{n:53. for n in df.name})


def test_runtime_recognized_refusal_FROM_SINK_aborts_no_continuation(tmp_path,monkeypatch):
 from test_trend_cel47_storage import context,fake_financial_context,records
 RUN=module('cel_run47');G=module('cel_grid47');S=module('cel_sel47')
 bundle,rate,ledger=context(RUN,tmp_path,'typed_save_failure')
 finished,wide=fake_financial_context(RUN,bundle,monkeypatch);calls=[];sunk=[]
 def producer(bundle,p):calls.append(p.name);return wide(),wide()
 def sink(p,wc,wn):
  sunk.append(p.name)
  raise S.UnitRefusal47('voter_exit_unknown',dict(bar_index=1,votes=[0,-1,0],was_holding=True,ticker='IRAO',decision_key=100,decision_day='2015-01-21'))
 def forbidden(*a,**kw):raise AssertionError('selection reached after save failure')
 monkeypatch.setattr(RUN.R13,'wides13',producer);monkeypatch.setattr(RUN.PICK,'selection47',forbidden)
 with pytest.raises(S.UnitRefusal47):RUN.run_krug47(bundle,rate,__import__('pandas').DataFrame(),51.882352941176474,log=lambda *a:None,ledger=ledger,series_sink=sink)
 assert calls==[G.CONTROL,G.krug47()[0].name] and sunk==[G.krug47()[0].name]
 assert [r['status'] for r in records(ledger.path)]==['started']
 assert not (tmp_path/'outcomes47.json').exists()

@pytest.mark.parametrize('forbidden',[True,False,None])
def test_runtime_unfinalized_census_forbids_any_completed_key(tmp_path,monkeypatch,forbidden):
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,[A.DECLARED[0]])
 census=deepcopy(out);census.pop('completed',None)
 census['status']='TERMINAL_CENSUS_UNFINALIZED'
 path=tmp_path/'terminal_census47.json'
 monkeypatch.setattr(RUN,'CENSUS47',path)
 (tmp_path/'attempts47.jsonl').write_bytes(ledger.path.read_bytes())
 path.write_text(json.dumps(census,allow_nan=False))
 values={n:1. for n in saves};edges={n:G.neighbours_names(n) for n in saves}
 # Positive control ensures rejection below is not an unrelated fake-path error.
 actual=RUN.k_values47(values,edges)
 assert all(np.isnan(actual[n]) for n in saves if A.FAMILY[n]=='G47A')
 bad=deepcopy(census);bad['completed']=forbidden
 path.write_text(json.dumps(bad,allow_nan=False))
 with pytest.raises(ValueError):RUN.k_values47(values,edges)


def test_runtime_saved_allblocked_empty_selection_emits_NONE(tmp_path,monkeypatch):
 import pandas as pd
 from test_trend_cel47_grid_select import rows
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,A.DECLARED)
 (tmp_path/'attempts47.jsonl').write_bytes(ledger.path.read_bytes())
 PICK=module('cel_select47');df=rows(G).iloc[:0].copy()
 selection=PICK.selection47(df,51.882352941176474,{},outcomes=out)
 path=tmp_path/'selection47.csv';selection.to_csv(path,index=False)
 saved=PICK.load_selection47(path,outcomes=out)
 chosen,none,dropped=PICK.select47(saved)
 assert chosen=={} and set(none)==set(O.SPECS) and len(selection)==0


def test_runtime_saved_partial_UNKNOWN_K_can_render_without_fake_zero(tmp_path,monkeypatch):
 import pandas as pd
 from test_trend_cel47_grid_select import rows
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,[A.DECLARED[0]])
 (tmp_path/'attempts47.jsonl').write_bytes(ledger.path.read_bytes())
 PICK=module('cel_select47');DOC=module('cel_doc47')
 df=rows(G);df=df[df.name.isin(saves)].copy()
 df.loc[df.fam.str.rstrip('0')=='G47A','K_k']=np.nan
 selection=PICK.selection47(df,51.882352941176474,{n:53. for n in saves},outcomes=out)
 assert selection.loc[selection.fam=='G47A','K_orig_k'].isna().all()
 path=tmp_path/'selection47.csv';selection.to_csv(path,index=False)
 monkeypatch.setattr(DOC,'SELECTION47',path)
 # Isolate document formatting from the separately tested saved selector.
 monkeypatch.setattr(DOC.PICK,'select47',lambda *a,**kw:({},dict.fromkeys(O.SPECS,'UNKNOWN/unit-incomplete'),[]))
 for key,value in dict(krug=47,ret=20.,expo=.3,tpy_k=10.,dd_port=-3.,ret_next=20.).items():df[key]=value
 monkeypatch.setattr(DOC.KAL,'dev_factor',lambda:1.)
 text=DOC.build(df,stats={},control={'wr_orig':51.882352941176474,'sha256':'0'*64,'comparison_wr_orig':52.57,'comparison_sha256':'1'*64},outcomes=out)
 assert isinstance(text,str) and 'UNKNOWN' in text


def test_runtime_untyped_header_csv_still_refuses_object_bool(tmp_path,monkeypatch):
 import pandas as pd
 from test_trend_cel47_grid_select import rows
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,A.DECLARED)
 PICK=module('cel_select47');selection=PICK.selection47(rows(G).iloc[:0],51.882352941176474,{},outcomes=out)
 path=tmp_path/'raw_header.csv';selection.to_csv(path,index=False)
 with pytest.raises(ValueError):PICK.select47(pd.read_csv(path,keep_default_na=False))

@pytest.mark.parametrize('which',['missing_census','corrupt_empty_nonzero'])
def test_runtime_saved_missing_physical_proof_or_empty_nonzero_refused(tmp_path,monkeypatch,which):
 from test_trend_cel47_grid_select import rows
 blocked=A.DECLARED if which=='missing_census' else []
 RUN,G,ledger,out,saves=runtime_census(tmp_path,monkeypatch,blocked)
 PICK=module('cel_select47');df=rows(G);df=df[df.name.isin(saves)]
 selection=PICK.selection47(df,51.882352941176474,{n:53. for n in saves},outcomes=out)
 path=tmp_path/'corrupt_selection.csv';selection.iloc[:0].to_csv(path,index=False)
 if which=='missing_census':RUN.CENSUS47.unlink()
 with pytest.raises((ValueError,FileNotFoundError)):PICK.load_selection47(path,outcomes=out)
