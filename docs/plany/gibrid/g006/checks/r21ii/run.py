import json,csv,io,gzip,hashlib,subprocess,sys
from pathlib import Path
from operations import profile
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[5]
def load(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):
 with (HERE/n).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def rows(p):
 with gzip.open(p,'rt',newline='') as f:return list(csv.DictReader(f))
def write(n,records,fields):
 out=io.StringIO(newline='');w=csv.DictWriter(out,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(records)
 with (HERE/n).open('xb') as f:
  with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as z:z.write(out.getvalue().encode())
def main():
 assert (HERE/'SYNTHETIC_PASS.json').exists() and not (HERE/'FREEZE.json').exists()
 assert subprocess.check_output(['git','branch','--show-current'],cwd=REPO)==b'gl3-v-gibrid\n'
 i=HERE.parent/'r21i';e=HERE.parent/'r20e'
 locks={}
 for directory in (i,e):
  lock=load(directory/'FREEZE.json')
  for n,h in lock['files'].items():assert sha(directory/n)==h
  locks[directory.name]=dict(freeze_sha256=sha(directory/'FREEZE.json'),files=lock['files'])
 line_index=rows(i/'LINES.csv.gz');documents=rows(i/'DOCUMENTS.csv.gz')
 limits=rows(i/'R20_F_LIMITS.csv.gz');assert len(limits)==1053
 assert all(r['content_status']=='unknown' and r['reason']=='missing_safe_section_mask' and r['training_admission']=='closed' for r in limits)
 refs=load(e/'R20_E_REFERENCES.json');assert len(refs)==len(documents)==122
 docmap={r['path']:r for r in documents};assert len(docmap)==122
 by_path={r['path']:[] for r in refs}
 for r in line_index:
  assert r['path'] in by_path;by_path[r['path']].append(r)
 for r in refs:
  assert r['status']=='verified_document_version' and r['expected_sha256']==r['actual_sha256']==docmap[r['path']]['sha256']
  assert r['commit']==docmap[r['path']]['commit']=='26a2d256dd7e929f58f648a3104cf7a091c0be82'
 save('SOURCE_LOCK.json',locks) # Written before first document subprocess.
 calls=[];summaries=[]
 for ordinal,r in enumerate(refs):
  payload={k:r[k] for k in ('path','commit','expected_sha256')};payload['lines']=by_path[r['path']]
  process=subprocess.run([sys.executable,str(HERE/'worker.py')],input=json.dumps(payload).encode(),stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
  try:value=json.loads(process.stdout)
  except Exception:value={'status':'STOP','kind':'invalid_worker_output','line':0}
  if process.returncode or value['status']!='PASS':
   save('FIRST_STOP.json',dict(document_ordinal=ordinal,path=r['path'],kind=value.get('kind','worker_failure'),line=value.get('line',0)))
   raise SystemExit(1)
  for c in value['calls']:
   assert set(c)=={'path','line','start','end','op','depth'} and c['path']==r['path']
  calls.extend(value['calls']);summaries.append(value['summary'])
 write('CALLS.csv.gz',calls,['path','line','start','end','op','depth'])
 write('SUMMARY.csv.gz',summaries,['path','eligible','matched','calls','nested','ops'])
 p=dict(status='PASS_R21_II_POSITIVE_PROJECTION_ONLY',documents=122,indexed_lines=len(line_index),
  eligible_lines=sum(r['eligible'] for r in summaries),matched_lines=sum(r['matched'] for r in summaries),
  calls=len(calls),nested_calls=sum(r['nested'] for r in summaries),profile=profile(summaries),
  text_exposed=False,source_bytes_saved=False,argument_values_exported=False,author_outputs_read_before_freeze=False,
  R20_F_identifiers_unchanged=1053,semantic_equivalence_checked=False,new_forecasts=0,new_losses=0,first_stops=[])
 save('PROTOCOL.json',p)
 names=['CALLS.csv.gz','SUMMARY.csv.gz','PROTOCOL.json','SOURCE_LOCK.json']
 save('FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',files={n:sha(HERE/n) for n in names}))
 print(json.dumps(p,ensure_ascii=False))
if __name__=='__main__':main()
