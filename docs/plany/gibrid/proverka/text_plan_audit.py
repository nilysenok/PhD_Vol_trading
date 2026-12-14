"""Local-only inventory of plan HTML, without models, linked files or networking."""
from pathlib import Path
import csv
import hashlib
import json
import re
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[2]
DOC=ROOT/'meetings';RAW=REPO/'data/regen/gl3v_gibrid'
STEMS=('повест','дивиденд','выкуп','капитал','реорганиз')
COLS=('year','id',*STEMS,'meeting_form','record_date')

def normalize(text):return ' '.join(text.split())
def extract(body):
 soup=BeautifulSoup(body,'html.parser');detail=soup.select_one('.detail-news')
 assert detail is not None,'Missing .detail-news'
 for tag in detail.find_all(['script','style','noscript','iframe','object','embed']):tag.decompose()
 text=normalize(detail.get_text(' ',strip=True));lower=text.casefold()
 fields={};counts={}
 for name in ('Форма проведения собрания','Дата фиксации'):
  rows=[]
  for tr in detail.find_all('tr'):
   cells=tr.find_all(['td','th'],recursive=False)
   if len(cells)==2 and normalize(cells[0].get_text(' ',strip=True))==name:
    rows.append(normalize(cells[1].get_text(' ',strip=True)))
  values=set(filter(None,rows));assert len(values)<=1,('Conflicting exact field',name,values)
  fields[name]=next(iter(values),'');counts[name]=len(rows)
 return dict(zip(STEMS,(int(stem in lower) for stem in STEMS))),fields,counts,text

def self_test():
 body='''<div>повест дивиденд выкуп капитал реорганиз</div><div class="detail-news"><p>ПОВЕСТКА дня</p><table><tr><td>Форма проведения собрания</td><td> Заочная&nbsp; форма </td></tr><tr><td>Дата фиксации</td><td>1 января 2019 г.</td></tr><tr><td>Дата фиксации</td><td>not exact</td><td>extra</td></tr><tr><td>Дата фиксации списка</td><td>wrong label</td></tr></table><a href="never-read.pdf">Вложение</a><script>капитал дивиденд</script></div>'''
 flags,fields,counts,text=extract(body)
 assert flags==dict(zip(STEMS,(1,0,0,0,0)))
 assert fields['Форма проведения собрания']=='Заочная форма' and fields['Дата фиксации']=='1 января 2019 г.'
 assert counts=={'Форма проведения собрания':1,'Дата фиксации':1}
 empty=extract('<div class="detail-news"><p>Нет сведений</p></div>')
 assert all(v==0 for v in empty[0].values()) and all(v=='' for v in empty[1].values())
 try:extract('<div class="detail-news"><table><tr><td>Дата фиксации</td><td>A</td></tr><tr><td>Дата фиксации</td><td>B</td></tr></table></div>')
 except AssertionError:pass
 else:raise AssertionError('Conflicting fields must fail')
 print('PASS synthetic: detail boundary, exact two cells, whitespace, missing values, conflict, no attachment reads',flush=True)

def main():
 self_test();rows=[];manifest=[];summaries=[];first=[]
 for year in range(2014,2026):
  read=DOC/f'READ_{year}.csv';content=read.read_bytes();assert read.is_file()
  with read.open(newline='') as stream:table=list(csv.DictReader(stream))
  plans=[row for row in table if row['status']=='plan'];seen={};selected=[]
  for row in plans:
   key=row['id'];assert re.fullmatch(r'[1-9][0-9]*',key) and re.fullmatch('[0-9a-f]{64}',row['sha256'])
   assert int(row['time'][:4])==year
   if key in seen:
    assert seen[key]['sha256']==row['sha256'];continue
   seen[key]=row
   candidates=[RAW/'disclosure_g005'/str(year)/(key+'.html'),RAW/'meetings'/str(year)/(key+'.html')]
   files=[path for path in candidates if path.is_file()];assert files,('Missing HTML',year,key)
   for path in files:assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],('SHA mismatch',year,key,str(path))
   path=files[0];body=path.read_bytes();flags,fields,counts,text=extract(body)
   item=dict(year=year,id=key,**flags,meeting_form=fields['Форма проведения собрания'],record_date=fields['Дата фиксации'])
   rows.append(item);selected.append((row,item))
   manifest.append(dict(year=year,id=key,path=str(path.relative_to(REPO)),sha256=row['sha256'],text_sha256=hashlib.sha256(text.encode()).hexdigest(),text_chars=len(text),meeting_form_exact_rows=counts['Форма проведения собрания'],record_date_exact_rows=counts['Дата фиксации'],local_copies=len(files)))
  summary=dict(year=year,read_rows=len(table),plan_rows=len(plans),unique_plan_ids=len(selected),duplicate_plan_rows=len(plans)-len(selected),**{stem:sum(item[stem] for _,item in selected) for stem in STEMS},meeting_form_present=sum(bool(item['meeting_form']) for _,item in selected),record_date_present=sum(bool(item['record_date']) for _,item in selected),read_sha256=hashlib.sha256(content).hexdigest())
  summaries.append(summary)
  if selected:
   row,item=min(selected,key=lambda pair:(pair[0]['time'],int(pair[0]['id'])))
   first.append(dict(year=year,id=row['id'],time=row['time'],**{col:item[col] for col in COLS if col not in ('year','id')}))
  print('PASS year',json.dumps(summary,ensure_ascii=False),flush=True)
 assert len(rows)==len({(r['year'],r['id']) for r in rows})
 for filename,data,columns in [('TEXT_PLAN_AUDIT.csv',rows,COLS),('TEXT_PLAN_AUDIT_MANIFEST.csv',manifest,None),('TEXT_PLAN_AUDIT_YEARS.csv',summaries,None),('TEXT_PLAN_AUDIT_FIRST.csv',first,None)]:
  with (ROOT/'proverka'/filename).open('w',newline='') as stream:
   writer=csv.DictWriter(stream,fieldnames=columns or list(data[0]));writer.writeheader();writer.writerows(data)
 print('PASS total publications',len(rows),'all SHA matched; no author result files, networking, attachments, forecasts or scores read',flush=True)
if __name__=='__main__':main()
