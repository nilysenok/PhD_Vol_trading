"""Independent local-only REGION news parser; no network and no model metrics."""
from pathlib import Path
from collections import defaultdict
from decimal import Decimal,InvalidOperation
from datetime import datetime,timedelta
import argparse
import csv
import hashlib
import json
import re
from urllib.parse import urljoin
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).parent
INDEX=ROOT/'docs/plany/gibrid/disclosure_g005/index/2019'
RAW=ROOT/'data/regen/gl3v_gibrid/disclosure_g005/2019'
MONTHS={m:i+1 for i,m in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split())}
ISIN_RE=r'[A-Z]{2}[A-Z0-9]{9}\d'


def norm(x):return re.sub(r'\s+',' ',str(x or '')).strip()


def date(x):
    s=norm(x);m=re.search(r'(\d{1,2})\.(\d{1,2})\.(20\d{2})',s)
    if m:return f'{m[3]}-{int(m[2]):02d}-{int(m[1]):02d}'
    m=re.search(r'(\d{1,2})\s+('+'|'.join(MONTHS)+r')\s+(20\d{2})',s,re.I)
    if m:return f'{m[3]}-{MONTHS[m[2].lower()]:02d}-{int(m[1]):02d}'
    m=re.search(r'20\d{2}-\d{2}-\d{2}',s)
    return m[0] if m else ''


def number(x):
    s=norm(x).replace(' ','').replace(',','.')
    try:return str(Decimal(s)) if s and Decimal(s).is_finite() else ''
    except InvalidOperation:return ''


def identities():
    rows=list(csv.DictReader((OUT/'region_isin17.csv').open()))
    assert len(rows)==17 and len({r['isin'] for r in rows})==17
    for r in rows:
        expanded=''.join(str(int(c,36)) for c in r['isin']);digits=list(map(int,expanded))
        assert sum((2*d//10+2*d%10) if j%2 else d for j,d in enumerate(reversed(digits)))%10==0
    return {r['isin']:r['ticker'] for r in rows}


def index_records(folder=INDEX):
    byid=defaultdict(list)
    for path in sorted(folder.glob('*.json')):
        obj=json.loads(path.read_text())
        for r in obj.get('records',[]):byid[int(r['id'])].append(dict(r,index_file=path.name))
    out={}
    for ident,rows in byid.items():
        times=sorted({r['dt'] for r in rows});symbols=sorted({t for r in rows for t in r.get('symbols',[])})
        isins=sorted({t for r in rows for t in r.get('isin',[])})
        out[ident]=dict(publication_at_msk=times[0],publication_conflict=len(times)!=1,
            index_times='|'.join(times),symbols='|'.join(symbols),index_isin='|'.join(isins),
            index_files='|'.join(sorted({r['index_file'] for r in rows})))
    return out


def kv(table):
    out=defaultdict(list)
    for tr in table.find_all('tr'):
        cells=tr.find_all('td',recursive=False)
        if len(cells)>=2 and all(not norm(t.get_text(' ',strip=True)) for t in cells[2:]):
            out[norm(cells[0].get_text(' ',strip=True))].append(norm(cells[1].get_text(' ',strip=True)))
    return out


def sections(soup):
    out=[]
    for table in soup.find_all('table'):
        heads=table.find_all('thead',recursive=False)
        if len(heads)<=1:out.append(table);continue
        current=[]
        for node in table.children:
            if getattr(node,'name',None)=='thead' and current:
                out.append(BeautifulSoup('<table>'+''.join(map(str,current))+'</table>','html.parser').table);current=[]
            if getattr(node,'name',None) in ('thead','tbody','tr'):current.append(node)
        if current:out.append(BeautifulSoup('<table>'+''.join(map(str,current))+'</table>','html.parser').table)
    return out


def pick(values,pattern):
    selected=[v for k,vs in values.items() if re.search(pattern,k,re.I) for v in vs]
    return '|'.join(dict.fromkeys(selected))


def securities(table):
    head=next((tr for tr in table.find_all('tr') if len(tr.find_all(['td','th'],recursive=False))>1 and any('ISIN' in norm(t.get_text()).upper() for t in tr.find_all(['td','th'],recursive=False))),None)
    if head is None:return []
    columns=[norm(t.get_text(' ',strip=True)) for t in head.find_all(['td','th'],recursive=False)]
    out=[];after=False
    for tr in table.find_all('tr'):
        if tr is head:after=True;continue
        if not after:continue
        cells=tr.find_all('td',recursive=False)
        if cells and len(cells)<=len(columns):
            values=[norm(t.get_text(' ',strip=True)) for t in cells]+['']*(len(columns)-len(cells))
            row=dict(zip(columns,values))
            for col,value in list(row.items()):
                if 'ISIN' in col and col!='ISIN':
                    isin=re.search(ISIN_RE,value);row['ISIN']=isin[0] if isin else ''
                    row['Депозитарный код выпуска']=norm(value.split('/',1)[1]) if '/' in value else ''
                if col=='Референс КД по ЦБ':row['Референс КД по ценной бумаге']=value
                if col=='Регистрационный номер':row['Номер государственной регистрации выпуска']=value
            out.append(row)
    return out


def message(title,fields):
    raw_function=pick(fields,r'функци.*сообщ|тип сообщ|назначени.*сообщ')
    raw_status=pick(fields,r'статус')
    text=(title+' '+raw_function+' '+raw_status).lower()
    function='CANC' if re.search(r'отмен|аннулир|\bcanc\b',text) else 'REPL' if re.search(r'обновл|измен[её]н|исправл|дополн|\brepl\b',text) else 'NEWM' if re.search(r'\bnewm\b',text) else 'not_explicit'
    stage='meeting_result' if re.search(r'прошедш|результат.*собран|итог.*собран',title.lower()) else 'notice'
    return function,raw_function,raw_status,stage


def proposals(tables):
    out=[]
    for table in tables:
        if 'Результаты голосования' not in table.get_text(' ',strip=True):continue
        for tr in table.find_all('tr'):
            cells=[norm(t.get_text(' ',strip=True)) for t in tr.find_all('td',recursive=False)]
            if len(cells)<3 or not re.search('дивиденд',cells[1],re.I):continue
            text=cells[1]
            amounts=re.findall(r'([\d]+(?:[.,]\d+)?)\s*(?:рубл\w*|руб\.)\s*(?:\([^)]{0,140}\))?\s*(?:копеек\s*)?на\s+одну\s+(?:обыкновенную\s+)?(?:именную\s+)?(?:бездокументарную\s+)?акци',text,re.I)
            rec=re.search(r'имеющ\w*\s+право\s+на\s+(?:получение\s+дивидендов|их\s+получение)[^.;]{0,80}',text,re.I)
            record=date(rec[0]) if rec else ''
            if not record:
                reverse=re.search(r'Установить\s+(\d{1,2}\s+\w+\s+20\d{2})\s+года\s+как\s+дату[^.;]{0,150}получение\s+дивидендов',text,re.I)
                record=date(reverse[1]) if reverse else ''
            approved=re.search(r'Принято\s*:\s*(Да|Нет)',cells[2],re.I)
            classes='mixed' if re.search('привилег',text,re.I) and re.search('обыкновен',text,re.I) else 'preferred' if re.search('привилег',text,re.I) else 'ordinary' if re.search('обыкновен',text,re.I) else 'unspecified'
            out.append(dict(proposal_id=cells[0],proposal_approved=approved[1].lower() if approved else '',
                proposal_class=classes,amount=number(amounts[0]) if len(amounts)==1 else '',amount_candidates='|'.join(map(number,amounts)),
                record_date=record,currency='RUB' if amounts else '',
                ordinary_no_payment=bool(re.search(r'обыкновен[^.;]{0,100}не\s+выплач',text,re.I)),
                proposal_text_sha256=hashlib.sha256(text.encode()).hexdigest()))
    return out


def parse_file(path,meta,mapping):
    html=path.read_bytes();soup=BeautifulSoup(html,'html.parser');tables=sections(soup)
    title=norm(soup.find('h1').get_text(' ',strip=True)) if soup.find('h1') else ''
    fields=defaultdict(list);sec=[];payments=[]
    for table in tables:
        top=table.find('tr')
        caption=norm(top.get_text(' ',strip=True)) if top else ''
        for k,vs in kv(table).items():
            if re.search(r'статус|функци.*сообщ|тип сообщ|назначени.*сообщ',k,re.I):fields[k]+=vs
        if 'Реквизиты корпоративного действия' in caption:
            for k,vs in kv(table).items():fields[k]+=vs
        if 'Информация о ценных бумагах' in caption:sec+=securities(table)
        if 'Информация о выплате дивидендов' in caption:payments.append(kv(table))
    function,rawfun,status,stage=message(title,fields)
    body_date=soup.select_one('.post-date')
    body_publication_date=date(body_date.get_text(' ',strip=True)) if body_date else ''
    pubdate=meta['publication_at_msk'][:10]
    known_from=(datetime.fromisoformat(pubdate)+timedelta(days=1)).date().isoformat() if pubdate else ''
    attachments=sorted({urljoin('https://www.region-dk.ru',a['href']) for a in soup.find_all('a',href=True)
        if '/upload/' in a['href'] and re.search(r'\.(?:pdf|docx?|xlsx?|html?)(?:$|\?)',a['href'],re.I)})
    base=dict(news_id=int(path.stem),url=f'https://www.region-dk.ru/news/{path.stem}/',**meta,
        body_publication_date=body_publication_date,known_from_date_conservative=known_from,
        attachment_urls='|'.join(attachments),attachment_count=len(attachments),
        html_sha256=hashlib.sha256(html).hexdigest(),ca_reference=pick(fields,r'^Референс корпоративного действия$'),
        ca_type=pick(fields,r'^Код типа корпоративного действия$'),ca_label=pick(fields,r'^Тип корпоративного действия$'),
        message_function=function,message_function_raw=rawfun,status_raw=status,stage=stage,title_sha256=hashlib.sha256(title.encode()).hexdigest(),
        fixation_date_raw=pick(fields,r'^Дата (?:и время )?фиксации(?: списка)?$'))
    if not sec:
        isins=sorted(set(re.findall(ISIN_RE,title))) or ['']
        sec=[{'ISIN':i} for i in isins]
    parsed=[];votes=proposals(tables)
    for item in sec:
        isin=item.get('ISIN','');code=item.get('Депозитарный код выпуска','');category=item.get('Категория','')
        row=dict(base,isin=isin,ticker=mapping.get(isin,''),issuer=item.get('Эмитент',''),security_category=category,
            security_reference=item.get('Референс КД по ценной бумаге',''),security_code=code,registration_number=item.get('Номер государственной регистрации выпуска',''),
            fraction_denominator_raw=item.get('Знаменатель для дробного выпуска',''))
        ordinary='обыкновен' in category.lower();preferred='привилег' in category.lower()
        row['target_ordinary']=bool(isin in mapping and ordinary and not preferred)
        matches=[pay for pay in payments if pick(pay,r'^Депозитарный код выпуска$')==code and code]
        flag=[]
        if not base['publication_at_msk']:flag.append('missing_publication_index')
        if base['publication_conflict']:flag.append('publication_conflict')
        if not body_publication_date:flag.append('missing_body_publication_date')
        if body_publication_date and body_publication_date!=pubdate:flag.append('publication_body_index_mismatch')
        if not base['ca_reference']:flag.append('missing_ca_reference')
        if attachments and not tables:flag.append('attachment_not_parsed')
        if not category:flag.append('missing_security_category')
        if isin not in mapping:flag.append('outside_17_ordinary_isin')
        if preferred:flag.append('preferred_excluded')
        if row['fraction_denominator_raw']:flag.append('fractional_depository_code_no_rescale')
        if function=='not_explicit' and not rawfun:flag.append('message_function_not_explicit')
        if not status:flag.append('status_not_explicit')
        if base['ca_type']=='DVCA':
            pay=matches[0] if len(matches)==1 else defaultdict(list)
            record_date=date(base['fixation_date_raw']);amount=number(pick(pay,r'^Размер дивидендов на одну'))
            currency=pick(pay,r'^Валюта платежа$');note=flag.copy()
            if len(matches)!=1:note.append('ambiguous_or_missing_payment_block')
            if not record_date:note.append('missing_dividend_record_date')
            if record_date and record_date<pubdate:note.append('record_date_before_publication')
            if not amount:note.append('missing_per_security_amount')
            if not currency:note.append('missing_currency')
            parsed.append(dict(row,record_kind='dividend_notice',record_date=record_date,amount=amount,currency=currency,
                proposal_id='',proposal_approved='',proposal_class='',ordinary_no_payment=False,amount_candidates='',proposal_text_sha256='',flags='|'.join(note)))
        elif votes:
            for vote in votes:
                note=flag.copy()
                if vote['proposal_class']=='preferred':note.append('proposal_preferred_excluded')
                if vote['ordinary_no_payment']:note.append('explicit_no_payment_for_ordinary')
                if vote['proposal_class'] in ('mixed','unspecified'):note.append('proposal_class_needs_manual_review')
                if not vote['amount']:note.append('proposal_amount_needs_manual_review')
                if not vote['record_date']:note.append('proposal_record_needs_manual_review')
                if vote['record_date'] and vote['record_date']<pubdate:note.append('record_date_before_publication')
                parsed.append(dict(row,record_kind='meeting_resolution',**vote,flags='|'.join(note)))
        else:
            parsed.append(dict(row,record_kind='other_or_unstructured',record_date='',amount='',currency='',proposal_id='',proposal_approved='',
                proposal_class='',ordinary_no_payment=False,amount_candidates='',proposal_text_sha256='',flags='|'.join(flag+['not_structured_dividend_notice'])))
    return parsed


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check',action='store_true')
    ap.add_argument('--year',type=int,choices=range(2014,2026),default=2019)
    ap.add_argument('--complete-html-count',type=int,required=True,help='Owner-confirmed completed local download count')
    args=ap.parse_args();year=args.year
    raw=RAW.parent/str(year);folder=INDEX.parent/str(year)
    paths=sorted(raw.glob('*.html'))
    assert len(paths)==args.complete_html_count>0,'Local year is not completely downloaded'
    mapping=identities();index=index_records(folder);rows=[];files=[]
    from region_index_audit import audit
    index_checks=audit(folder,raw,mapping)
    for path in paths:
        ident=int(path.stem);meta=index.get(ident,dict(publication_at_msk='',publication_conflict=False,index_times='',symbols='',index_isin='',index_files=''))
        if meta['publication_at_msk'] and not meta['publication_at_msk'].startswith(str(year)+'-'):raise ValueError('Publication outside requested year')
        rows+=parse_file(path,meta,mapping);files.append(dict(news_id=ident,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size))
    assert rows,'No local HTML; wait for owner download'
    for r in rows:
        r['ordinary_dividend_fields_complete']=bool(r['target_ordinary'] and r['amount'] and r['record_date'] and r['currency']
            and r['record_kind'] in ('dividend_notice','meeting_resolution') and r['proposal_class'] in ('','ordinary'))
    index_manifest=[]
    for path in sorted(folder.glob('*.json')):
        obj=json.loads(path.read_text());entries=obj.get('records',[])
        index_manifest.append(dict(file=path.name,url=obj.get('url',''),index_html_sha256=obj.get('sha256',''),
            json_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),records=len(entries),
            min_dt=min((r['dt'] for r in entries),default=''),max_dt=max((r['dt'] for r in entries),default='')))
    outputs=[(f'region_parsed{year}.csv',rows),(f'region_html_manifest{year}.csv',files),
             (f'region_index_manifest{year}.csv',index_manifest),(f'region_index_checks{year}.csv',index_checks)]
    for name,records in outputs:
        text_fields=list(dict.fromkeys(k for r in records for k in r));dest=OUT/name
        import io
        buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=text_fields,lineterminator='\n');w.writeheader();w.writerows(records)
        if args.check:assert dest.read_text()==buf.getvalue()
        else:dest.write_text(buf.getvalue())
    print('Local HTML:',len(files),'records:',len(rows),'target ordinary:',sum(r['target_ordinary'] for r in rows))


if __name__=='__main__':main()
