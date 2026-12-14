"""Independent classification of the retained pre-denial snippets, without network."""
import csv,hashlib,json
import audit as a
p=a.SOURCE/'S12_evidence.csv'
with p.open(newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==7 and len({r['id'] for r in rows})==7
expected={'WEB-0-13':(2016,5),'WEB-1-9':(2019,2),'WEB-2-22':(2019,11),'WEB-2-44':(2019,11),'TITLE-2014':(2014,2),'TITLE-2017':(2017,2),'TITLE-2018':(2018,2)}
result=[]
for r in rows:
 year,month=expected[r['id']];assert a.allowed(r['url'],year,month)
 scope=r['scope'];assert scope in ('indexed_extract','title_only','unreadable')
 if scope!='unreadable':
  assert 1<=int(r['pdf_page'])<=int(r['reported_pages'])
 else:assert not r['excerpt'] and not r['pdf_page'] and not r['reported_pages']
 text=a.normal(r['excerpt']);tenor=('six months' if 'six month' in text else 'three months' if 'three month' in text else '')
 if scope=='title_only':assert a.cover_ok(r['excerpt'],year,month)
 result.append(dict(id=r['id'],url=r['url'],page=r['pdf_page'],scope=scope,terms='|'.join(a.candidates(r['excerpt'])),fx_candidate_from_excerpt=a.fx_candidate(r['excerpt']),tenor_in_excerpt=tenor,public_release_date_confirmed=False,raw_pdf_hash_confirmed=False,independently_retrieved=False,manual_note_used_as_evidence=False))
with (a.OUT/'EVIDENCE_REVIEW.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
with (a.OUT/'INPUTS.csv').open('a',newline='') as f:
 w=csv.writer(f);w.writerow([str(p.relative_to(a.ROOT)),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()])
for r in result:print(json.dumps(r,ensure_ascii=False))
print('PASS7 snippet records classified; origin content and revision dates remain unverified; zero network requests')
