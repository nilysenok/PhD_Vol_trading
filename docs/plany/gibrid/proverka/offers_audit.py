"""Independent local offers index/body audit. No network, forecasts or outcomes."""
from pathlib import Path
from datetime import datetime
from urllib.parse import urlparse,parse_qs
import hashlib,json,re,csv
from collections import Counter,defaultdict
from bs4 import BeautifulSoup

HERE=Path(__file__).parent
DOC=HERE.parent/'offers'
MONTHS={v:i+1 for i,v in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split())}
NAMES={'AFLT':'аэрофлот','ALRS':'алроса','HYDR':'русгидро','IRAO':'интер рао','LKOH':'лукойл','LSRG':'лср','MGNT':'магнит','MOEX':r'московск\w*\s*бирж','MTLR':'мечел','MTSS':'мтс','NVTK':'новатэк','OGKB':'огк','PHOR':'фосагро','RTKM':'ростелеком','SBER':'сбербанк','TATN':'татнефть','VTBR':'втб'}


def clean(x):return re.sub(r'\s+',' ',str(x or '')).strip()
def sha(data):return hashlib.sha256(data).hexdigest()
def read(path):return json.loads(path.read_text())


def parse_index(html):
 soup=BeautifulSoup(html,'html.parser');rows=[]
 for card in soup.select('.news-tab.active .news-column-item'):
  link=card.select_one('a[href]');assert link
  ident=re.fullmatch(r'/news/(\d+)/',link['href']);assert ident
  title=card.select_one('.news-column-item-title');stamp=card.select_one('.news-column-item-date');assert title and stamp
  raw_title=' '.join(title.stripped_strings)
  time=datetime.strptime(clean(stamp.get_text(' ',strip=True)),'%d.%m.%Y %H:%M:%S').isoformat()
  rows.append(dict(id=int(ident[1]),dt=time,title=raw_title,title_sha=sha(raw_title.encode())))
 pages={1}
 for link in soup.select('.news-tab.active .pagination a[href]'):
  query=parse_qs(urlparse(link['href']).query)
  if 'PAGEN_1' in query:pages.add(int(query['PAGEN_1'][0]))
 #Responsive desktop/mobile blocks repeat the same notice in one HTML.
 unique={}
 for row in rows:
  old=unique.get(row['id']);assert old is None or old==row,('DOM duplicate conflict',old,row)
  unique[row['id']]=row
 return list(unique.values()),max(pages)


def parse_body(html,mapping):
 soup=BeautifulSoup(html,'html.parser');primary=soup.select('.detail-news');assert len(primary)==1
 body=primary[0];dates=soup.select('.post-date');assert len(dates)==1
 raw_date=clean(dates[0].get_text(' ',strip=True));match=re.fullmatch(r'(\d{1,2})\s+([а-я]+)\s+(20\d{2})',raw_date,re.I);assert match,raw_date
 day=datetime(int(match[3]),MONTHS[match[2].lower()],int(match[1])).date().isoformat()
 fields=defaultdict(set)
 for tr in body.select('table tr'):
  cells=tr.find_all(['td','th'],recursive=False)
  if len(cells)==2:
   key=clean(cells[0].get_text(' ',strip=True)).rstrip(':').lower();value=clean(cells[1].get_text(' ',strip=True))
   if key in ('код типа корпоративного действия','референс корпоративного действия'):fields[key].add(value)
 codes=sorted(fields['код типа корпоративного действия']);refs=sorted(fields['референс корпоративного действия'])
 table_text=' '.join(table.get_text(' ',strip=True) for table in body.select('table'))
 isins=sorted(isin for isin in mapping if re.search(r'(?<![A-Z0-9])'+re.escape(isin)+r'(?![A-Z0-9])',table_text))
 title=soup.select_one('.post-title') or body.find('h1');assert title
 return dict(body_date=day,isin=isins,code=codes,ref=refs,title_sha=sha(' '.join(title.stripped_strings).encode()))


def audit():
 mapping={r['isin']:r['ticker'] for r in read(DOC/'ISIN17.json')}
 independent={r['isin']:r['ticker'] for r in csv.DictReader((HERE/'region_isin17.csv').open())}
 assert mapping==independent and len(mapping)==17
 logs=[json.loads(line) for line in (DOC/'HTTP_LOG.jsonl').read_text().splitlines()]
 log_by_path={r['path']:r for r in logs};assert len(logs)==len(log_by_path)
 for r in logs:
  assert urlparse(r['url']).netloc=='www.region-dk.ru'
  assert datetime.fromisoformat(r['started'])<=datetime.fromisoformat(r['retrieved'])
  path=DOC/r['path'];data=path.read_bytes();assert sha(data)==r['sha256'] and len(data)==r['bytes']
  query=parse_qs(urlparse(r['url']).query)
  if query:assert 2014<=int(query['y'][0])<=2025
 allrows={};provenance=[];selected_all={};expected_raw=set();pages_count=query_rows=0;diagnostics=[]
 for year in range(2014,2026):
  union={};query_sets=defaultdict(set)
  for prefix,term in [('tend','TEND'),('bids','BIDS'),('buyback','выкуп')]:
   paths=sorted((DOC/'index'/str(year)).glob(prefix+'_*.json'));assert paths
   assert [int(p.stem.split('_')[1]) for p in paths]==list(range(1,len(paths)+1))
   sequence=[]
   for page,path in enumerate(paths,1):
    info=read(path);query=parse_qs(urlparse(info['url']).query)
    assert query['y']==[str(year)] and query['q']==[term] and int(query.get('PAGEN_1',['1'])[0])==page
    raw=DOC/'index_html'/str(year)/(path.stem+'.html');data=raw.read_bytes()
    assert sha(data)==info['sha256'];log=log_by_path[str(raw.relative_to(DOC))];assert log['url']==info['url']
    rows,last=parse_index(data);assert last==info['links_to']==len(paths) and len(rows)==len(info['records'])
    for r,stored in zip(rows,info['records']):
     assert all(r[k]==stored[k] for k in ('id','dt','title_sha'))
     assert r['dt'].startswith(str(year)+'-');sequence.append(r)
     prior=union.get(r['id']);assert prior is None or all(prior[k]==r[k] for k in ('dt','title_sha'))
     union[r['id']]=r;query_sets[r['id']].add(prefix)
    provenance.append(dict(path=str(raw.relative_to(DOC)),sha256=sha(data),retrieved=log['retrieved']))
    pages_count+=1;query_rows+=len(rows)
   assert len({r['id'] for r in sequence})==len(sequence)
   assert [r['dt'] for r in sequence]==sorted([r['dt'] for r in sequence],reverse=True)
  published=read(DOC/f'INDEX_ALL_{year}.json')
  assert set(union)=={int(r['id']) for r in published}
  for r in published:
   assert r['dt']==union[r['id']]['dt'] and r['title_sha']==union[r['id']]['title_sha']
   assert set(r['queries'])==query_sets[r['id']]
  selected={}
  for ident,r in union.items():
   title=clean(r['title']).lower()
   match_isin=any(re.search(r'(?<![A-Z0-9])'+isin+r'(?![A-Z0-9])',r['title']) for isin in mapping)
   match_name=any(re.search(name,title) or ticker.lower() in title for ticker,name in NAMES.items())
   if match_isin or match_name:selected[ident]=r
  manifest=read(DOC/f'MANIFEST_{year}.json');expected={int(r['id']) for r in manifest}
  for item in manifest:
   assert item['dt']==union[int(item['id'])]['dt'] and item['title_sha']==union[int(item['id'])]['title_sha']
  if set(selected)!=expected:diagnostics.append(dict(year=year,kind='prefilter_difference',only_independent=sorted(set(selected)-expected),only_supplied=sorted(expected-set(selected))))
  assert set(selected)==expected,diagnostics
  details=read(DOC/f'DETAILS_{year}.json');assert {int(r['id']) for r in details}==expected
  raw_paths={int(p.stem):p for p in (DOC/'raw'/str(year)).glob('*.html')};assert set(raw_paths)==expected
  for r in details:
   ident=int(r['id']);assert r['dt']==union[ident]['dt'] and r['title_sha']==union[ident]['title_sha']
   assert r['url']==f'https://www.region-dk.ru/news/{ident}/'
   data=raw_paths[ident].read_bytes();assert sha(data)==r['sha256'] and len(data)==r['bytes']
   assert log_by_path[str(raw_paths[ident].relative_to(DOC))]['sha256']==sha(data)
   assert log_by_path[str(raw_paths[ident].relative_to(DOC))]['url']==r['url']
   selected_all[ident]=(year,r,raw_paths[ident]);expected_raw.add(ident)
   provenance.append(dict(path=str(raw_paths[ident].relative_to(DOC)),sha256=sha(data),retrieved=log_by_path[str(raw_paths[ident].relative_to(DOC))]['retrieved']))
  assert not set(allrows)&set(union);allrows.update(union)
 own=[];issues=[];classified=[]
 for ident,(year,stored,path) in sorted(selected_all.items()):
  parsed=parse_body(path.read_bytes(),mapping);meta=read(DOC/stored['metadata'])
  assert parsed['isin']==sorted(meta['ordinary_isin17_mentions'])
  assert parsed['body_date']==meta['body_publication_date']
  for field,key in [('Код типа корпоративного действия','code'),('Референс корпоративного действия','ref')]:
   expected=sorted({clean(item['value']) for item in meta['status_fields'] if clean(item['field']).rstrip(':').lower()==field.lower()})
   assert parsed[key]==expected,(ident,field,parsed[key],expected)
  same_day=parsed['body_date']==stored['dt'][:10]
  flags=[]
  if not same_day:flags.append('index_body_day_mismatch')
  if parsed['title_sha']!=stored['title_sha']:flags.append('index_body_title_changed')
  if len(parsed['code'])!=1:flags.append('missing_or_ambiguous_primary_code')
  if len(parsed['ref'])!=1:flags.append('missing_or_ambiguous_reference')
  eligible=same_day and len(parsed['code'])==len(parsed['ref'])==1 and parsed['code'][0] in ('BIDS','TEND') and bool(parsed['isin'])
  if not parsed['isin']:flags.append('no_exact_ordinary_isin_in_tables')
  if len(parsed['code'])==1 and parsed['code'][0] not in ('BIDS','TEND'):flags.append('other_primary_code')
  if flags:issues.append(dict(id=ident,flags=flags,**parsed))
  classified.append(dict(id=ident,eligible=eligible,**parsed))
  if eligible:
   for isin in parsed['isin']:
    own.append(dict(id=ident,timestamp=stored['dt'],body_date=parsed['body_date'],isin=isin,ticker=mapping[isin],code=parsed['code'][0],ref=parsed['ref'][0],html_sha256=sha(path.read_bytes()),timestamp_source='index_exact_time_body_day_agrees'))
 fields=['id','timestamp','body_date','isin','ticker','code','ref','html_sha256','timestamp_source']
 with (HERE/'OFFERS_INFORMATION_INDEPENDENT.csv').open('w') as stream:
  writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(own)
 (HERE/'OFFERS_AMBIGUITIES.json').write_text(json.dumps(issues,ensure_ascii=False,indent=2)+'\n')
 (HERE/'OFFERS_BODY_CLASSIFICATION.json').write_text(json.dumps(classified,ensure_ascii=False,indent=2)+'\n')
 report=dict(status='PASS_INVENTORY_AND_MESSAGE_PARSE_NOT_FULL_VINTAGE_PROOF',index_pages=pages_count,query_rows=query_rows,unique_ids=len(allrows),detail_html=len(selected_all),http_records=len(logs),information_rows=len(own),information_unique_ids=len({r['id'] for r in own}),codes=dict(Counter(r['code'] for r in own)),ambiguities=issues,provenance=provenance,no_network=True,no_predictions=True,scope='2014–2025, union TEND/BIDS/выкуп, fixed prefilter, current saved archive only')
 assert (pages_count,len(allrows),len(selected_all),len(logs))==(127,668,77,204)
 assert {r['path'] for r in provenance}==set(log_by_path)
 (HERE/'OFFERS_CHECK.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({k:v for k,v in report.items() if k not in ('provenance','ambiguities')},ensure_ascii=False))
 print('Ambiguities/exclusions',json.dumps(issues,ensure_ascii=False))


if __name__=='__main__':audit()
