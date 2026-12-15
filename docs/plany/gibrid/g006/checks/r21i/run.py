"""R21-I metadata consumer; source document decoding remains in worker."""
import csv,io,gzip,json,hashlib,subprocess,sys
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[5]
def load(p):return json.loads(p.read_bytes())
def save(n,v):
 with (HERE/n).open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frozen(directory,name,section):
 lock=load(directory/name)
 for n,h in (lock[section] if section else lock).items():assert sha(directory/n)==h
 return lock

def write_csv(n,rows,fields):
 text=io.StringIO(newline='');w=csv.DictWriter(text,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
 with (HERE/n).open('xb') as f:
  with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as z:z.write(text.getvalue().encode())
def main():
 assert (HERE/'SYNTHETIC_PASS.json').exists() and not (HERE/'FREEZE.json').exists()
 assert subprocess.check_output(['git','branch','--show-current'],cwd=REPO)==b'gl3-v-gibrid\n'
 e=HERE.parent/'r20e';d=HERE.parent/'r20d'
 frozen(e,'FREEZE.json','files');frozen(d,'FROZEN.json',None)
 refs=load(e/'R20_E_REFERENCES.json');ids=load(d/'R20_D_IDENTIFIERS.json')
 assert len(refs)==122 and len(ids)==1053
 assert all(r['status']=='verified_document_version' and r['actual_sha256']==r['expected_sha256'] for r in refs)
 assert len({r['path'] for r in refs})==122
 rows=[];documents=[];types=Counter();bit_counts=Counter()
 for ordinal,r in enumerate(refs):
  p=subprocess.run([sys.executable,str(HERE/'worker.py'),r['path'],r['expected_sha256']],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
  try:value=json.loads(p.stdout)
  except Exception:value={'status':'STOP','kind':'invalid_worker_output'}
  if p.returncode!=0 or value['status']!='PASS_STRUCTURAL_INDEX':
   save('FIRST_STOP.json',dict(document_ordinal=ordinal,path=r['path'],kind=value.get('kind','worker_failure')))
   raise SystemExit(1)
  indexed=value['rows'];start=len(rows)
  for line in indexed:
   assert line['path']==r['path'] and set(line)=={'path','line','start','end','sha256','mask','element_type','heading_level','item_number'}
   assert line['line']==len(rows)-start+1
   types[line['element_type']]+=1
   for bit in range(53):
    if line['mask']&(1<<bit):bit_counts[bit]+=1
   rows.append(line)
  documents.append(dict(path=r['path'],commit=r['commit'],sha256=r['actual_sha256'],status='indexed_verified_version',lines=len(indexed)))
 fields=['path','line','start','end','sha256','mask','element_type','heading_level','item_number']
 write_csv('LINES.csv.gz',rows,fields)
 write_csv('DOCUMENTS.csv.gz',documents,['path','commit','sha256','status','lines'])
 limits=[]
 for i in ids:
  limits.append(dict(ordinal=i['ordinal'],n=i['n'],pravilo=i['pravilo'],card_reference_id=i['card_reference_id'],amendment_reference_id=i['amendment_reference_id'],
   content_status='unknown',reason='missing_safe_section_mask',training_admission='closed',section_whitelist='[]'))
 write_csv('R20_F_LIMITS.csv.gz',limits,list(limits[0]))
 protocol=dict(status='PASS_R21_I_STRUCTURAL_ONLY',documents=122,identifiers=1053,decoded_documents=122,lines=len(rows),element_types=dict(types),
  bit_presence_counts={str(k):v for k,v in sorted(bit_counts.items())},text_exported=False,source_bytes_saved=False,
  title_tokens_exported=False,section_whitelist=[],relations_compared=0,new_forecasts=0,new_losses=0,
  author_outputs_read_before_freeze=False,first_stops=[])
 save('PROTOCOL.json',protocol)
 names=['LINES.csv.gz','DOCUMENTS.csv.gz','R20_F_LIMITS.csv.gz','PROTOCOL.json']
 save('FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',files={n:sha(HERE/n) for n in names}))
 print(json.dumps({k:v for k,v in protocol.items() if k not in ('bit_presence_counts',)},ensure_ascii=False))
if __name__=='__main__':main()
