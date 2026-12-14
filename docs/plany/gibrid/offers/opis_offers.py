"""Read-only REGION archive inventory, bounded to y=2014..2025."""
import argparse
import csv
from collections import defaultdict,Counter
import hashlib
import json
import re
import subprocess
import time
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import parse_qs,urlsplit,urlencode
import sys
from bs4 import BeautifulSoup

PROJECT=Path(__file__).resolve().parents[4]
sys.path.insert(0,str(PROJECT))
from models_v2.gl3v.gibrid import disclosure_index as source
from models_v2.gl3v.gibrid.disclosure_pages import ISIN
ROOT=Path(__file__).parent
QUERIES={'tend':'TEND','bids':'BIDS','buyback':'выкуп'}
YEARS=tuple(range(2014,2026));EXAMPLE=105785;ALLOWED_IDS={}
ORIGINAL_FETCH=source.fetch

def now():return datetime.now(timezone.utc).isoformat()
def sha(body):return hashlib.sha256(body).hexdigest()
def save(path,obj):
 path.parent.mkdir(parents=True,exist_ok=True)
 text=json.dumps(obj,ensure_ascii=False,indent=2)+'\n'
 if path.exists():
  if path.read_text()!=text:raise ValueError(('Existing source artifact differs',path))
 else:
  with path.open('x') as out:out.write(text)

def authorize(url):
 parts=urlsplit(url)
 if parts.scheme!='https' or parts.netloc!='www.region-dk.ru' or parts.fragment:raise ValueError(url)
 if parts.path=='/news/':
  q=parse_qs(parts.query)
  if set(q)-{'y','q','PAGEN_1'} or len(q.get('y',[]))!=1 or len(q.get('q',[]))!=1:raise ValueError(url)
  year=int(q['y'][0]);phrase=q['q'][0]
  if year not in YEARS or phrase not in QUERIES.values():raise ValueError(url)
  page=int(q.get('PAGEN_1',['1'])[0])
  if page<1:raise ValueError(url)
  key=next(k for k,v in QUERIES.items() if v==phrase)
  return ROOT/'index_html'/str(year)/f'{key}_{page:04d}.html'
 m=re.fullmatch(r'/news/(\d+)/',parts.path)
 if not m or parts.query or int(m[1]) not in ALLOWED_IDS:raise ValueError(('Detail absent from admitted index',url))
 year=ALLOWED_IDS[int(m[1])]
 if year not in YEARS:raise ValueError(year)
 return ROOT/'raw'/str(year)/f'{int(m[1])}.html'

def fetch(url):
 path=authorize(url)
 if path.exists():return path.read_bytes()
 for attempt in range(3):
  started=now()
  try:
   body=ORIGINAL_FETCH(url);break
  except subprocess.CalledProcessError as e:
   with (ROOT/'HTTP_LOG.jsonl').open('a') as log:log.write(json.dumps(dict(url=url,started=started,failed=now(),code=e.returncode))+'\n')
   if attempt==2 or e.returncode not in (6,7,28,52,56):raise
   time.sleep(2*(attempt+1))
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('xb') as out:out.write(body)
 with (ROOT/'HTTP_LOG.jsonl').open('a') as log:
  log.write(json.dumps(dict(url=url,started=started,retrieved=now(),sha256=sha(body),bytes=len(body),path=str(path.relative_to(ROOT))))+'\n')
 return body

source.fetch=fetch

def identities():
 rows=list(csv.DictReader((ROOT.parent/'proverka/region_isin17.csv').open()))
 assert len(rows)==17 and {r['ticker']:r['isin'] for r in rows}==ISIN
 return set(ISIN.values())

def probe():
 rows=[]
 for year in YEARS:
  for key,phrase in QUERIES.items():
   url=source.BASE+'?'+urlencode(dict(y=year,q=phrase));path=ROOT/'index'/str(year)/f'{key}_0001.json'
   if path.exists():obj=json.loads(path.read_text());assert obj['url']==url
   else:
    body=fetch(url);records,count=source.parse(body,year,phrase)
    obj=dict(url=url,sha256=sha(body),links_to=count,records=records);save(path,obj)
   body=(ROOT/'index_html'/str(year)/f'{key}_0001.html').read_bytes();assert sha(body)==obj['sha256']
   row=dict(year=year,query=key,phrase=phrase,pages=obj['links_to'],first_records=len(obj['records']),upper_records=obj['links_to']*len(obj['records']))
   rows.append(row);print('PROBE',json.dumps(row,ensure_ascii=False),flush=True)
 path=ROOT/'VOLUME_ESTIMATE.csv'
 with path.open('w') as out:
  writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
 print('PROBE_TOTAL pages',sum(r['pages'] for r in rows),'upper_records',sum(r['upper_records'] for r in rows),flush=True)

def validate(year):
 union={};provenance={};stats=[];isin=identities()
 for key,phrase in QUERIES.items():
  paths=sorted((ROOT/'index'/str(year)).glob(f'{key}_*.json'));assert paths
  seen=set();end=None;stop=1
  for page,path in enumerate(paths,1):
   assert path.stem==f'{key}_{page:04d}'
   obj=json.loads(path.read_text());parts=urlsplit(obj['url']);q=parse_qs(parts.query)
   assert q.get('y')==[str(year)] and q.get('q')==[phrase] and int(q.get('PAGEN_1',['1'])[0])==page
   assert authorize(obj['url'])==ROOT/'index_html'/str(year)/f'{key}_{page:04d}.html'
   assert sha(authorize(obj['url']).read_bytes())==obj['sha256']
   stop=max(stop,int(obj['links_to']))
   for r in obj['records']:
    assert int(r['dt'][:4])==year and r['id'] not in seen and (end is None or end>=r['dt'])
    seen.add(r['id']);end=r['dt']
    if r['id'] in union and union[r['id']]!=r:raise ValueError(('Index conflict',year,r['id'],key))
    union[r['id']]=r;provenance.setdefault(r['id'],[]).append(key)
  assert len(paths)==stop
  stats.append(dict(year=year,query=key,pages=len(paths),records=len(seen),pagination_complete=True))
 selected=[]
 for ident,r in sorted(union.items()):
  reason=[]
  if r['symbols']:reason.append('issuer_name_or_ticker')
  if set(r['isin'])&isin:reason.append('ordinary_isin17')
  if ident==EXAMPLE:reason.append('explicit_reference_example')
  if reason:selected.append(dict(**r,queries=provenance[ident],selection_reason=reason))
 save(ROOT/f'INDEX_ALL_{year}.json',[dict(**r,queries=provenance[i]) for i,r in sorted(union.items())])
 save(ROOT/f'MANIFEST_{year}.json',selected)
 return union,selected,stats

def full_index():
 allstats=[];total=0;selected_count=0;example=[]
 for year in YEARS:
  for key in QUERIES:source.inventory(year,key,ROOT,QUERIES)
  union,selected,stats=validate(year);allstats+=stats;total+=len(union);selected_count+=len(selected)
  if EXAMPLE in union:example.append(dict(year=year,**union[EXAMPLE]))
  print('INDEX_COMPLETE',year,'union',len(union),'selected',len(selected),flush=True)
 check=ROOT/'INDEX_CHECK.json';stamp=json.loads(check.read_text())['checked_at'] if check.exists() else now()
 save(check,dict(status='PASS',checked_at=stamp,query_statistics=allstats,union_count=total,selected_count=selected_count,example=example))
 print('INDEX_TOTAL',total,'selected',selected_count,'example',example,flush=True)

def primary_meta(body,r):
 soup=BeautifulSoup(body,'html.parser')
 if b'detail-news' not in body:raise ValueError(('Unknown article template',r['id']))
 title=soup.find('h1');label=soup.select_one('.post-date')
 label=label.get_text(' ',strip=True) if label else ''
 months={v:i+1 for i,v in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split())}
 day=re.search(r'(\d{1,2})\.(\d{1,2})\.(20\d{2})',label)
 if day:date=f'{day[3]}-{int(day[2]):02d}-{int(day[1]):02d}'
 else:
  day=re.search(r'(\d{1,2})\s+('+'|'.join(months)+r')\s+(20\d{2})',label,re.I)
  date=f'{day[3]}-{months[day[2].lower()]:02d}-{int(day[1]):02d}' if day else ''
 if date and date!=r['dt'][:10]:raise ValueError(('Publication differs from bounded index',r['id'],date,r['dt']))
 tables=' '.join(t.get_text(' ',strip=True) for t in soup.find_all('table'))
 isins=sorted(set(re.findall(r'RU[A-Z0-9]{10}',tables)))
 fields=[]
 for tr in soup.select('table tr'):
  cells=tr.find_all(['td','th'],recursive=False)
  if len(cells)>=2:
   k=' '.join(cells[0].stripped_strings);v=' '.join(cells[1].stripped_strings)
   if re.search(r'статус|функци.*сообщ|тип.*корпоратив|код.*корпоратив|референс|идентификатор.*действ',k,re.I):fields.append(dict(field=k,value=v))
 return dict(news_id=r['id'],publication_at_index=r['dt'],body_publication_label=label,body_publication_date=date,
  title=title.get_text(' ',strip=True) if title else '',isins_in_article_tables=isins,
  ordinary_isin17_mentions=sorted(set(isins)&identities()),status_fields=fields,
  completeness_flags=([] if date else ['body_publication_date_unparsed'])+([] if isins else ['no_isin_in_article_tables']))

def details():
 for year in YEARS:
  union,selected,_=validate(year)
  for ident in union:ALLOWED_IDS[ident]=year
  result=[]
  for j,r in enumerate(selected,1):
   url=source.BASE+f'{r["id"]}/';body=fetch(url);meta=primary_meta(body,r)
   save(ROOT/'metadata'/str(year)/f'{r["id"]}.json',meta)
   result.append(dict(**r,url=url,sha256=sha(body),bytes=len(body),metadata=f'metadata/{year}/{r["id"]}.json'))
   if j==1 or j%20==0 or j==len(selected):print('DETAIL',year,j,len(selected),r['id'],flush=True)
  save(ROOT/f'DETAILS_{year}.json',result)
  print('DETAIL_COMPLETE',year,len(result),flush=True)

def reference():
 found=[]
 for year in YEARS:
  union,selected,_=validate(year)
  for ident in union:ALLOWED_IDS[ident]=year
  if EXAMPLE in union:found.append((year,union[EXAMPLE]))
 if not found:
  save(ROOT/'EXAMPLE_CHECK.json',dict(status='NOT_IN_BOUNDED_INDEX',news_id=EXAMPLE,no_detail_request=True))
  print('EXAMPLE not found; no unbounded detail request',flush=True);return
 assert len(found)==1
 year,r=found[0];body=fetch(source.BASE+f'{EXAMPLE}/');meta=primary_meta(body,r)
 save(ROOT/'metadata'/str(year)/f'{EXAMPLE}.json',meta)
 save(ROOT/'EXAMPLE_CHECK.json',dict(status='PRESERVED_FOR_REVIEW',year=year,sha256=sha(body),**meta))
 security=[];soup=BeautifulSoup(body,'html.parser')
 for table in soup.find_all('table'):
  rows=table.find_all('tr')
  for j,tr in enumerate(rows):
   header=[' '.join(c.stripped_strings) for c in tr.find_all(['td','th'],recursive=False)]
   if 'ISIN' not in header or 'Категория' not in header:continue
   for candidate in rows[j+1:]:
    values=[' '.join(c.stripped_strings) for c in candidate.find_all(['td','th'],recursive=False)]
    if len(values)!=len(header):continue
    record=dict(zip(header,values))
    if re.fullmatch(r'RU[A-Z0-9]{10}',record.get('ISIN','')):security.append(record)
 security=list({json.dumps(r,ensure_ascii=False,sort_keys=True):r for r in security}.values())
 targets=[r for r in security if r['ISIN'] in identities()]
 assert len(targets)==1 and targets[0]['ISIN']==ISIN['VTBR'] and 'обыкновенные' in targets[0]['Категория'].lower()
 save(ROOT/'EXAMPLE_SECURITY_CHECK.json',dict(status='PASS',news_id=EXAMPLE,publication_date=meta['body_publication_date'],target_ticker='VTBR',security_rows=security))
 print('EXAMPLE',json.dumps(meta,ensure_ascii=False),flush=True)

def selftest():
 for year in (2013,2026,2027):
  try:authorize(source.BASE+'?'+urlencode(dict(y=year,q='TEND')))
  except ValueError:pass
  else:raise AssertionError(year)
 for url in ['https://example.com/news/?y=2019&q=TEND',source.BASE,source.BASE+'105785/']:
  try:authorize(url)
  except ValueError:pass
  else:raise AssertionError(url)
 assert len(identities())==17
 print('SELFTEST year/source/detail gates and ISIN17 PASS',flush=True)

def check():
 allstats=[];years=[];total=selected_total=0;mentions={k:0 for k in ISIN};missing_date=0;with_target=0;titles_update=0;titles_cancel=0
 for year in YEARS:
  union,selected,stats=validate(year);allstats+=stats;total+=len(union);selected_total+=len(selected)
  for ident in union:ALLOWED_IDS[ident]=year
  details=json.loads((ROOT/f'DETAILS_{year}.json').read_text())
  assert {r['id'] for r in details}=={r['id'] for r in selected} and len(details)==len(selected)
  paths=list((ROOT/'raw'/str(year)).glob('*.html'))
  assert {int(p.stem) for p in paths}=={r['id'] for r in selected}
  for r in details:
   body=(ROOT/'raw'/str(year)/f'{r["id"]}.html').read_bytes();assert sha(body)==r['sha256']
   meta=json.loads((ROOT/r['metadata']).read_text());assert meta==primary_meta(body,r)
   missing_date+=not bool(meta['body_publication_date']);with_target+=bool(meta['ordinary_isin17_mentions'])
   title=meta['title'].lower();titles_update+=bool(re.search(r'обнов|измен|уточн|повтор',title));titles_cancel+=bool(re.search(r'отмен|отзыв',title))
   for ticker,isin in ISIN.items():mentions[ticker]+=isin in meta['ordinary_isin17_mentions']
  years.append(dict(year=year,union=len(union),selected=len(selected),html=len(paths)))
 requests=[]
 for line in (ROOT/'HTTP_LOG.jsonl').read_text().splitlines():
  r=json.loads(line);path=authorize(r['url'])
  if 'sha256' in r:assert sha(path.read_bytes())==r['sha256']
  requests.append(r)
 assert all(p.name in map(str,YEARS) for p in (ROOT/'index').iterdir() if p.is_dir())
 pages=sum(s['pages'] for s in allstats)
 assert len(list((ROOT/'index_html').glob('*/*.html')))==pages
 save(ROOT/'ISIN17.json',[dict(ticker=k,isin=v) for k,v in sorted(ISIN.items())])
 result=dict(status='PASS_INVENTORY_NOT_PIT_ADMISSION',years=years,pages=pages,query_records=sum(s['records'] for s in allstats),unique_ids=total,selected_html=selected_total,
  html_with_isin17_mention=with_target,html_without_isin17_mention=selected_total-with_target,missing_body_publication_date=missing_date,
  title_update_hint=titles_update,title_cancel_or_withdrawal_hint=titles_cancel,isin17_mentions=mentions,http_success=sum('sha256' in r for r in requests),http_failed=sum('failed' in r for r in requests),
  no_2026_requests=True,no_other_hosts=True,no_model_metrics=True,card_sha256=sha((ROOT/'CARD_INVENTORY.md').read_bytes()))
 save(ROOT/'FINAL_CHECK.json',result)
 print('FINAL_CHECK',json.dumps(result,ensure_ascii=False),flush=True)

def chains():
 grouped=defaultdict(list);missing=[];codes=Counter()
 for path in sorted((ROOT/'metadata').glob('*/*.json')):
  r=json.loads(path.read_text())
  refs=[x['value'] for x in r['status_fields'] if x['field']=='Референс корпоративного действия']
  primary=[x['value'] for x in r['status_fields'] if x['field']=='Код типа корпоративного действия']
  codes.update(primary)
  if len(refs)!=1:missing.append(r['news_id']);continue
  key=refs[0],tuple(r['isins_in_article_tables'])
  grouped[key].append(dict(news_id=r['news_id'],publication_at_index=r['publication_at_index'],primary_codes=primary,status_fields=r['status_fields']))
 rows=[dict(reference=key[0],isins=list(key[1]),messages=sorted(values,key=lambda r:(r['publication_at_index'],r['news_id']))) for key,values in sorted(grouped.items())]
 save(ROOT/'CAREF_CHAINS.json',rows)
 result=dict(status='PRESERVED_CHAINS_NOT_LIFECYCLE_ADMISSION',groups=len(rows),repeated_groups=sum(len(r['messages'])>1 for r in rows),messages=sum(len(r['messages']) for r in rows),missing_or_ambiguous_ref=missing,primary_codes=dict(codes))
 save(ROOT/'CHAINS_CHECK.json',result)
 print('CHAINS_CHECK',json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['probe','index','reference','details','check','chains','selftest']);args=p.parse_args()
 print('START',now(),'CARD_SHA256',sha((ROOT/'CARD_INVENTORY.md').read_bytes()),flush=True)
 selftest()
 if args.action=='probe':probe()
 elif args.action=='index':full_index()
 elif args.action=='details':details()
 elif args.action=='reference':reference()
 elif args.action=='check':check()
 elif args.action=='chains':chains()
