"""Compare only two frozen structural outputs; never reopens source text."""
import csv,gzip,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;AUTHOR=HERE.parents[1]/'reserve/r21i'
FILES=('LINES.csv','ELEMENTS.csv','COVERAGE.csv','R20_F_LIMITATIONS.csv','PROTOCOL.json','INITIAL_PROTOCOL.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rows(p):
 opener=gzip.open if p.suffix=='.gz' else open
 with opener(p,'rt',newline='') as f:return list(csv.DictReader(f))
def main():
 of=load(HERE/'FREEZE.json');af=load(AUTHOR/'FREEZE.json')
 assert of['status']==af['status']=='FROZEN_BEFORE_COMPARISON'
 for n,h in of['files'].items():assert sha(HERE/n)==h
 for n in FILES:assert sha(AUTHOR/n)==af['files'][n]
 own=rows(HERE/'LINES.csv.gz');other=rows(AUTHOR/'LINES.csv')
 fields=('path','line','start','end','sha256','mask')
 assert len(own)==len(other)==3789
 for i,(r,a) in enumerate(zip(own,other)):
  assert all(r[k]==a[k] for k in fields),('line_index',i)
 elements=[]
 for r in own:
  if r['element_type'] in ('heading','numbered_item'):
   elements.append(dict(path=r['path'],type='heading' if r['element_type']=='heading' else 'point',
    number=r['heading_level'] if r['element_type']=='heading' else r['item_number'],
    **{k:r[k] for k in ('line','start','end','sha256')}))
 ae=rows(AUTHOR/'ELEMENTS.csv')
 assert len(elements)==len(ae)==477
 # Element type spelling is checked separately from the exact structural tuple.
 for i,(r,a) in enumerate(zip(elements,ae)):
  assert all(r[k]==a[k] for k in ('path','number','line','start','end','sha256')),('element',i)
  assert (r['type']=='heading' and a['type']=='heading') or (r['type']=='point' and a['type'] in ('point','ordered_point','numbered_item')),('element_type',i,a['type'])
 docs=rows(HERE/'DOCUMENTS.csv.gz');ac=rows(AUTHOR/'COVERAGE.csv');assert len(docs)==len(ac)==122
 acmap={r['path']:r for r in ac};assert len(acmap)==122
 for d in docs:
  a=acmap[d['path']];ll=[r for r in own if r['path']==d['path']];ee=[r for r in elements if r['path']==d['path']]
  mask=0
  for r in ll:mask|=int(r['mask'])
  assert d['sha256']==a['sha256'] and d['lines']==a['lines']
  assert int(a['bytes'])==int(ll[-1]['end']) and int(a['elements'])==len(ee) and int(a['mask_or'])==mask
 limits=rows(HERE/'R20_F_LIMITS.csv.gz');al=rows(AUTHOR/'R20_F_LIMITATIONS.csv');assert len(limits)==len(al)==1053
 er=load(HERE.parent/'r20e/R20_E_REFERENCES.json')
 idmap={r['reference_id']:acmap[r['path']]['reference_id'] for r in er}
 for i,(r,a) in enumerate(zip(limits,al)):
  for k in ('ordinal','n','pravilo','content_status','reason','training_admission'):assert r[k]==a[k],('limit',i,k)
  for kind in ('card','amendment'):
   rid=r[kind+'_reference_id'];expected='none' if rid=='' else idmap[int(rid)]
   assert expected==a[kind+'_reference_id'],('limit_reference',i,kind)
  assert r['section_whitelist']=='[]' and a['formula_reading']=='not_authorized' and a['relationship_status']=='not_checked'
 p=load(HERE/'PROTOCOL.json');ap=load(AUTHOR/'PROTOCOL.json');ip=load(AUTHOR/'INITIAL_PROTOCOL.json')
 assert p['decoded_documents']==ap['documents_decoded']==122 and p['lines']==ap['lines']==3789
 assert ap['elements']==477 and p['identifiers']==ap['identifiers']==1053
 assert ap['text_exposed'] is False and ap['source_bytes_saved'] is False and ap['semantic_comparison'] is False
 assert p['text_exported'] is False and p['source_bytes_saved'] is False
 assert p['section_whitelist']==ap['formula_mask']==[]
 assert ap['forecast_openings']==ap['loss_openings']==p['new_forecasts']==p['new_losses']==0
 assert ip['permission']=='53c573924' and ip['commit_R0']=='26a2d256dd7e929f58f648a3104cf7a091c0be82'
 result=dict(status='PASS_R21_I_STRUCTURAL_ONLY',lines_compared=3789,elements_compared=477,documents_compared=122,
  R20_F_identifiers_compared=1053,freeze_unchanged=True,discrepancies=[],text_reopened=False,author_code_read=False,
  format_differences=['own gzip CSV / author plain CSV','reference_id integers / d0001…; empty amendment / none',
  'own line-level syntax types / author separate ELEMENTS; only headings and numbered points form the common elements',
  'own section_whitelist=[] / author formula_reading=not_authorized and relationship_status=not_checked'],
  author_freeze_sha256=sha(AUTHOR/'FREEZE.json'))
 with (HERE/'COMPARISON.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
 print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
