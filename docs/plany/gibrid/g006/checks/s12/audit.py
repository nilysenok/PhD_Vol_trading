"""Independent local S12 metadata audit. Deliberately has no network operations."""
import csv,hashlib,json,re
from pathlib import Path
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'sources'
OUT=Path(__file__).resolve().parent
MONTHS={2:'february',5:'may',8:'august',11:'november'}
TERMS=('implied volatility','option implied','risk reversal','risk neutral','skew','volatility smile','sterling options','probability density','gbp')

def allowed(url,year,month):
 try:p=urlsplit(url)
 except ValueError:return False
 if p.scheme!='https' or p.netloc!='www.bankofengland.co.uk' or p.query or p.fragment:return False
 if p.username or p.password or '\\' in p.path or '%' in p.path or '..' in p.path.split('/'):return False
 if not 2014<=year<=2019 or month not in MONTHS:return False
 series='monetary-policy-report' if (year,month)==(2019,11) else 'inflation-report'
 stem=MONTHS[month]+'-'+str(year)+'.pdf'
 prefix=f'/-/media/boe/files/{series}/{year}/'
 paths=[prefix+stem,prefix+series+'-'+stem,prefix+MONTHS[month]+'/'+series+'-'+stem]
 return p.path in paths

def normal(text):
 text=re.sub(r'(?<=\w)[-\u00ad]\s*\n\s*(?=\w)','',text)
 text=re.sub(r'\s+',' ',text.lower().replace('-',' ')).strip()
 for joined,spaced in [('optionimplied','option implied'),('riskneutral','risk neutral'),('riskreversal','risk reversal')]:text=text.replace(joined,spaced)
 return text

def candidates(text):
 n=normal(text);n=re.sub(r'implied volatilities','implied volatility',n)
 return [term for term in TERMS if term in n]

def cover_ok(text,year,month):
 n=normal(text);title='monetary policy report' if(year,month)==(2019,11)else'inflation report'
 return title in n and f'{MONTHS[month]} {year}' in n

def fx_candidate(text):
 n=normal(text);n=re.sub(r'implied volatilities','implied volatility',n)
 # Deliberately only a candidate, never confirmation of a numeric series.
 measures=any(t in n for t in ('implied volatility','option implied','risk reversal','risk neutral','volatility smile'))
 return measures and any(t in n for t in ('sterling','gbp','foreign exchange','exchange rate','currency'))

def read(name):
 with (SOURCE/name).open(newline='') as f:return list(csv.DictReader(f))

def main():
 inventory=read('S12_inventory.csv');requests=read('S12_requests.csv')
 expected=[f'{y}-{m:02}' for y in range(2014,2020) for m in MONTHS]
 assert [row['slot'] for row in inventory]==expected and len(inventory)==24
 assert len(requests)==1,'Expected globally stopped after first denial, no subsequent request'
 first=requests[0];assert first['slot']==expected[0] and first['attempt']=='1' and first['http']=='403'
 assert allowed(first['url'],2014,2)
 assert inventory[0]['slot']==first['slot'] and inventory[0]['url']==first['url'] and inventory[0]['outcome']=='denied'
 for i,row in enumerate(inventory):
  assert row['outcome']==('denied' if i==0 else 'not_checked')
  for field in ('sha256','pages','empty','created','modified','cover_title','candidates','fx_candidates','approved','public','correction'):assert row[field]=='',(row['slot'],field)
  if i:assert row['url']==''
 manifest=[]
 for name in ('S12_CARD.md','S12_inventory.csv','S12_requests.csv'):
  path=SOURCE/name;content=path.read_bytes();manifest.append(dict(path=str(path.relative_to(ROOT)),bytes=len(content),sha256=hashlib.sha256(content).hexdigest()))
 with (OUT/'INPUTS.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(manifest)
 report=dict(status='PASS_LOCAL_METADATA_ONLY',slots=24,denied=1,not_checked=23,request_rows=1,first_status=403,pdf_contents_verified=0,pdf_hashes_verified=0,publication_dates_verified=0,numerical_series_verified=0,network_requests_by_independent_auditor=0)
 (OUT/'CHECK.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
