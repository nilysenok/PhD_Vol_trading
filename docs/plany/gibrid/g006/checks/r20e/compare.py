"""Frozen R20-E result comparison only; never opens source documents or code."""
import csv,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;AUTHOR=HERE.parents[1]/'reserve/r20e'
FILES=('DOC_HASHES.csv','IDENTIFIERS.csv','PROTOCOL.json','INITIAL_PROTOCOL.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def csvrows(name):
 with (AUTHOR/name).open(newline='') as f:return list(csv.DictReader(f))
def main():
 own=load(HERE/'FREEZE.json');author=load(AUTHOR/'FREEZE.json')
 assert own['status']==author['status']=='FROZEN_BEFORE_COMPARISON'
 for n,h in own['files'].items():assert sha(HERE/n)==h
 for n in FILES:assert sha(AUTHOR/n)==author['files'][n]
 refs=load(HERE/'R20_E_REFERENCES.json');other=csvrows('DOC_HASHES.csv')
 ids=load(HERE/'R20_E_IDENTIFIERS.json');oi=csvrows('IDENTIFIERS.csv')
 assert len(refs)==len(other)==122 and len(ids)==len(oi)==1053
 author_refs={r['path']:r for r in other};assert len(author_refs)==122
 idmap={}
 for r in refs:
  a=author_refs[r['path']];idmap[r['reference_id']]=a['reference_id']
  for k in ('path','commit','expected_sha256','actual_sha256'):assert r[k]==a[k],(r['reference_id'],k)
  assert r['status']=='verified_document_version' and a['status']=='verified_sha256'
  assert r['reason'] is None
  assert int(a['expected_bytes'])==int(a['bytes_read'])>=0
 assert len(set(idmap.values()))==122
 for r,a in zip(ids,oi):
  assert r['ordinal']==int(a['ordinal']) and r['n']==int(a['n']) and r['pravilo']==a['pravilo']
  for kind in ('card','amendment'):
   rid=r[kind+'_reference_id']
   if rid is None:
    assert kind=='amendment' and a[kind+'_reference_id']=='none'
    assert r[kind+'_status']==a[kind+'_status']=='no_recorded_amendment'
   else:
    assert idmap[rid]==a[kind+'_reference_id']
    assert r[kind+'_status']=='verified_document_version' and a[kind+'_status']=='verified_sha256'
   assert r[kind+'_reason'] is None
  assert a['version_status']=='document_versions_verified'
 p=load(HERE/'R20_E_PROTOCOL.json');ap=load(AUTHOR/'PROTOCOL.json');ip=load(AUTHOR/'INITIAL_PROTOCOL.json')
 assert p['references']==ap['references']==122 and p['identifiers']==ap['identifiers']==1053
 assert p['commit']==ap['commit_R0']==ip['commit_R0']
 assert p['unknown']==0 and p['verified']==122
 assert ap['reference_statuses']=={'verified_sha256':122}
 assert ap['identifier_statuses']=={'document_versions_verified':1053}
 for field in ('document_text_decoded','document_bytes_saved','document_payload_printed','semantic_document_reading'):assert ap[field] is False
 assert p['text_decoded'] is False and p['document_bytes_saved'] is False
 assert p['section_whitelist']==ap['section_whitelist']==[]
 assert p['new_forecasts']==p['new_losses']==ap['forecast_openings']==ap['loss_openings']==0
 assert ip['stage']=='E' and ip['permission']=='3c0adacea' and ip['D_pass']=='4b965ed2d'
 result=dict(status='PASS_DOCUMENT_SHA',own_freeze_unchanged=True,author_result_hashes_checked=list(FILES),
  references_compared=122,identifiers_compared=1053,no_recorded_amendment=p['no_recorded_amendment'],discrepancies=[],
  format_differences=['reference_id: own integer / author d0001…','status verified_document_version / verified_sha256',
   'absent amendment: null / none','author exports byte counts and aggregate identifier status; own verifies complete size and return code internally'],
  author_freeze_sha256=sha(AUTHOR/'FREEZE.json'),author_code_read=False,source_documents_read_during_comparison=False,
  new_forecasts=0,new_losses=0)
 with (HERE/'COMPARISON.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
