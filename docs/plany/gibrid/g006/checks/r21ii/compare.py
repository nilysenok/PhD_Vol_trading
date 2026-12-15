"""Frozen structural results only; no source text or implementation access."""
import csv,gzip,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;AUTHOR=HERE.parents[1]/'reserve/r21ii'
FILES=('OPERATIONS.csv','DOCUMENTS.csv','GROUP_MASKS.csv','GROUPS.csv','OTHER_OPS.csv','PROTOCOL.json','INITIAL_PROTOCOL.json','INPUT_METADATA.json.gz')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):
 opener=gzip.open if p.suffix=='.gz' else open
 with opener(p,'rt',newline='') as f:return list(csv.DictReader(f))
def main():
 own=load(HERE/'FREEZE.json');author=load(AUTHOR/'FREEZE.json')
 assert own['status']==author['status']=='FROZEN_BEFORE_COMPARISON'
 for n,h in own['files'].items():assert sha(HERE/n)==h
 for n in FILES:assert sha(AUTHOR/n)==author['files'][n]
 calls=rows(HERE/'CALLS.csv.gz');acalls=rows(AUTHOR/'OPERATIONS.csv')
 assert len(calls)==len(acalls)==289
 assert calls==acalls
 docs=rows(HERE/'SUMMARY.csv.gz');adocs=rows(AUTHOR/'DOCUMENTS.csv')
 assert len(docs)==len(adocs)==122 and docs==adocs
 p=load(HERE/'PROTOCOL.json');ap=load(AUTHOR/'PROTOCOL.json');ip=load(AUTHOR/'INITIAL_PROTOCOL.json')
 assert {r['mask']:int(r['documents']) for r in rows(AUTHOR/'GROUP_MASKS.csv')}==p['profile']['intersection_masks']
 assert {int(r['group']):int(r['documents']) for r in rows(AUTHOR/'GROUPS.csv')}==dict(enumerate(p['profile']['group_document_counts'],1))
 other=[]
 for name in ('sign','std','var','cov','corr'):
  cc=[c for c in calls if c['op']==name]
  other.append(dict(op=name,documents=len({c['path'] for c in cc}),calls=len(cc)))
 actual={r['op']:(int(r['documents']),int(r['calls'])) for r in rows(AUTHOR/'OTHER_OPS.csv')}
 assert actual=={r['op']:(r['documents'],r['calls']) for r in other}
 otherdocs=len({c['path'] for c in calls if c['op'] in actual})
 assert otherdocs==p['profile']['other_operation_documents']==4
 for k in ('documents','calls','eligible_lines','matched_lines'):assert p[k]==ap[k]
 assert p['nested_calls']==ap['nested']==53
 for k in ('source_text_exposed','argument_values_exposed','source_bytes_saved','method_comparison','identity_claims','R20_F_changed'):assert ap[k] is False
 assert p['text_exposed'] is False and p['argument_values_exported'] is False
 assert p['R20_F_identifiers_unchanged']==1053
 assert p['new_forecasts']==p['new_losses']==ap['forecast_openings']==ap['loss_openings']==0
 assert ip['permission']=='53227e8ec' and ip['commit_R0']=='26a2d256dd7e929f58f648a3104cf7a091c0be82'
 # Check author input metadata against our independently frozen R21-I/E, not source documents.
 source=load(HERE/'SOURCE_LOCK.json')
 i=HERE.parent/'r21i';e=HERE.parent/'r20e'
 for directory in (i,e):
  assert sha(directory/'FREEZE.json')==source[directory.name]['freeze_sha256']
  for n,h in source[directory.name]['files'].items():assert sha(directory/n)==h
 lines=rows(i/'LINES.csv.gz');dmap={r['path']:r for r in rows(i/'DOCUMENTS.csv.gz')}
 inputs=json.loads(gzip.decompress((AUTHOR/'INPUT_METADATA.json.gz').read_bytes()))
 assert set(inputs)==set(dmap) and len(inputs)==122
 for path,v in inputs.items():
  ll=[r for r in lines if r['path']==path]
  assert v['sha256']==dmap[path]['sha256']
  assert v['bytes']==int(ll[-1]['end']) and v['expected_lines']==len(ll)
  assert v['lines']==[[int(r['line']),int(r['start']),int(r['end']),r['sha256'],int(r['mask'])] for r in ll]
 limits=rows(i/'R20_F_LIMITS.csv.gz')
 assert len(limits)==1053 and all(r['content_status']=='unknown' and r['reason']=='missing_safe_section_mask' and r['training_admission']=='closed' for r in limits)
 result=dict(status='PASS_R21_II_POSITIVE_PROJECTION_ONLY',own_freeze_unchanged=True,author_hashes_verified=list(FILES),
  calls_compared=289,documents_compared=122,input_lines_compared=3789,eligible_lines=3157,matched_lines=185,nested_calls=53,
  group_document_counts=p['profile']['group_document_counts'],intersection_masks=p['profile']['intersection_masks'],other_ops=other,
  R20_F_identifiers_unchanged=1053,discrepancies=[],format_differences=['own gzip CSV / author plain CSV','own protocol profile / author separate group tables'],
  author_freeze_sha256=sha(AUTHOR/'FREEZE.json'),source_text_reopened=False,author_code_read=False,new_forecasts=0,new_losses=0)
 with (HERE/'COMPARISON.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
