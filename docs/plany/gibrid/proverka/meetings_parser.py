"""Independent local HTML inventory for MEET/XMET. Never fetches or predicts."""
from pathlib import Path
from collections import Counter,defaultdict
from datetime import datetime,timedelta
import csv
import hashlib
import json
import re
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).parent
CACHES=[ROOT/'data/regen/gl3v_gibrid/disclosure_g005',ROOT/'data/regen/gl3v_gibrid/meetings']
DOC=ROOT/'docs/plany/gibrid/meetings'
MONTHS={v:i+1 for i,v in enumerate('января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split())}
ISIN=r'[A-Z]{2}[A-Z0-9]{9}\d'


def clean(x):return re.sub(r'\s+',' ',str(x or '')).strip()


def dates(value):
    """Return all explicit dates; no guessing a meeting date from prose."""
    found=[]
    patterns=[(r'(?<!\d)(\d{1,2})\.(\d{1,2})\.(20\d{2})(?!\d)',lambda m:(int(m[3]),int(m[2]),int(m[1]))),
              (r'(?<!\d)(\d{1,2})\s+('+'|'.join(MONTHS)+r')\s+(20\d{2})(?!\d)',lambda m:(int(m[3]),MONTHS[m[2].lower()],int(m[1]))),
              (r'(?<!\d)(20\d{2})-(\d{2})-(\d{2})(?!\d)',lambda m:(int(m[1]),int(m[2]),int(m[3])))]
    for pattern,convert in patterns:
        for m in re.finditer(pattern,clean(value),re.I):
            try:d=datetime(*convert(m)).date().isoformat()
            except ValueError:continue
            if d not in found:found.append(d)
    return sorted(found)


def rows(soup):
    for tr in soup.find_all('tr'):
        cells=tr.find_all(['td','th'],recursive=False)
        if cells:yield [clean(c.get_text(' ',strip=True)) for c in cells]


def securities(allrows):
    out=[];header=None;inside=False
    for row in allrows:
        if len(row)==1 and 'Информация о ценных бумагах' in row[0]:inside=True;header=None;continue
        if len(row)==1 and inside:inside=False;header=None
        if any('ISIN' in c for c in row) and any('Категория' in c or 'Тип фин' in c for c in row):header=row;inside=True;continue
        if inside and header and len(row)>=len(header) and any(re.search(ISIN,c) for c in row):
            record=dict(zip(header,row));record={clean(k):v for k,v in record.items()}
            combined=record.get('ISIN / Депозитарный код выпуска','')
            if combined:
                matches=re.findall(ISIN,combined);record['ISIN']=matches[0] if len(set(matches))==1 else ''
                record['Депозитарный код выпуска']=combined.split('/',1)[1].strip() if '/' in combined else ''
            if record not in out:out.append(record)
    return out


def parse(html,ident,mapping,meta=None,candidate=False):
    meta=meta or {};soup=BeautifulSoup(html,'html.parser');allrows=list(rows(soup))
    h=soup.find('h1');title=clean(h.get_text(' ',strip=True)) if h else ''
    raw_title=' '.join(h.stripped_strings) if h else ''
    fields=defaultdict(list);section='';general=defaultdict(list);raw_sections=defaultdict(list)
    for row in allrows:
        if len(row)==1:
            if row[0]:section=row[0]
            continue
        if len(row)<2 or len(row[0])>150:continue
        k=row[0].rstrip(':');v=row[1]
        if section in ('Параметры отмены','Реквизиты корпоративного действия'):raw_sections[section].append(row)
        if section=='Реквизиты корпоративного действия':fields[k].append(v)
        if section in ('','Сообщение','Реквизиты корпоративного действия') and re.search(r'функци.*сообщ|статус|предыдущее сообщение',k,re.I):general[k].append(v)
    def values(pattern,source=fields):
        return sorted({v for k,vs in source.items() if re.search(pattern,k,re.I) for v in vs if v})
    codes=values(r'^Код типа корпоративного действия$')
    # Related-action MEET rows and agenda text cannot qualify the document.
    if not any(code in ('MEET','XMET') for code in codes) and not candidate:return None
    flags=[]
    if not codes:flags.append('missing_primary_code')
    elif not any(code in ('MEET','XMET') for code in codes):flags.append('primary_code_not_MEET_XMET')
    if len(codes)!=1:flags.append('ambiguous_primary_code')
    reference=values(r'^Референс корпоративного действия$')
    if len(reference)!=1:flags.append('missing_or_ambiguous_reference')
    functions=values(r'функци.*сообщ',general);statuses=values(r'статус',general)
    function_text=' | '.join(functions).lower();titlelow=title.lower()
    function='not_explicit'
    if re.search(r'отмен|canc',function_text):function='cancel_message'
    elif re.search(r'замен|измен|коррект|repl',function_text):function='replace'
    elif re.search(r'повтор|дублик|copy',function_text):function='repeat'
    elif re.search(r'новое|первич|newm',function_text):function='new'
    if re.search(r'отзыв|отозван',titlelow+' '+function_text) and re.search(r'отмен',titlelow+' '+function_text):flags.append('cancellation_recall_requires_manual_review')
    title_function='not_explicit'
    for pattern,label in [(r'об отмене|отмена','cancel'),(r'изменени|изменён|изменен','changed'),(r'повторн','repeat')]:
        if re.search(pattern,titlelow):title_function=label;break
    cancellation_scope='message' if function=='cancel_message' or re.search(r'отмен[аеуы][^.;]{0,40}сообщени',titlelow) else ''
    if cancellation_scope!='message' and (re.search(r'отмен[аеуы][^.;]{0,80}(?:корпоративн|собрани)',titlelow) or any(re.search(r'\bCANC\b|отмен',s,re.I) for s in statuses)):cancellation_scope='event'
    results=any(len(r)==1 and 'Результаты голосования' in r[0] for r in allrows)
    retrospective=bool(re.search(r'прошедш|итог(?:ах|и|ов).*собрани|результат.*собрани',titlelow) or results)
    upcoming=bool(re.search(r'предстоящ|созыв|проведени[ия].*собрани',titlelow))
    planned=values(r'^Дата КД\s*\(план\.\)$');actual=values(r'^Дата КД\s*\(факт\.\)$')
    otherdates=values(r'дата.*(?:проведени|собрани)|собрани.*дата')
    if set(codes)&{'MEET','XMET'} and any(re.search(r'^Дата КД',k,re.I) and not re.fullmatch(r'Дата КД\s*\((?:план|факт)\.\)',k,re.I) for k in fields):flags.append('unhandled_meeting_date_label')
    planned_dates=sorted({d for value in planned for d in dates(value)})
    actual_dates=sorted({d for value in actual for d in dates(value)})
    meeting_dates=sorted(set(planned_dates+actual_dates+[d for v in otherdates for d in dates(v)]))
    if not meeting_dates:flags.append('missing_meeting_date')
    if len(meeting_dates)>1:flags.append('multiple_meeting_dates')
    if actual_dates:flags.append('actual_date_label_not_announcement_proof')
    if retrospective:flags.append('retrospective_document_not_early_calendar')
    body=soup.select_one('.post-date');body_raw=clean(body.get_text(' ',strip=True)) if body else ''
    body_dates=dates(body_raw);body_day=body_dates[0] if len(body_dates)==1 else ''
    indexed=sorted(set(meta.get('publication_at_msk_candidates',[])))
    if len(indexed)>1:flags.append('index_publication_conflict')
    indexed_day=indexed[0][:10] if len(indexed)==1 else ''
    if indexed_day and body_day and indexed_day!=body_day:flags.append('body_index_publication_mismatch')
    publication_day=indexed_day or body_day
    if not publication_day:flags.append('missing_publication_day')
    known=(datetime.fromisoformat(publication_day)+timedelta(days=1)).date().isoformat() if publication_day else ''
    if meeting_dates and known and all(d<known for d in meeting_dates):flags.append('meeting_before_known_day')
    if not functions:flags.append('message_function_not_explicit')
    if not statuses:flags.append('status_not_explicit')
    sec=securities(allrows);security=[]
    for item in sec:
        isin=item.get('ISIN','');category=item.get('Категория','') or item.get('Тип фин.инструмента','');lower=category.lower()
        ordinary='обыкновен' in lower and 'привилег' not in lower
        preferred='привилег' in lower
        security.append(dict(isin=isin,ticker=mapping.get(isin,''),category=category,ordinary=ordinary,preferred=preferred,
            target_ordinary=bool(isin in mapping and ordinary),issuer=item.get('Эмитент',''),security_reference=item.get('Референс КД по ценной бумаге',''),
            depository_code=item.get('Депозитарный код выпуска',''),raw=item))
    if not sec:
        flags.append('missing_security_table');security=[dict(isin=i,ticker=mapping.get(i,''),category='',ordinary=False,preferred=False,target_ordinary=False,raw={}) for i in sorted(set(re.findall(ISIN,title)))]
    if not any(s['target_ordinary'] for s in security):flags.append('no_verified_target_ordinary_class')
    attachments=sorted({a['href'] for a in soup.find_all('a',href=True) if '/upload/' in a['href']})
    return dict(news_id=int(ident),primary_code=codes,reference=reference,title=title,html_sha256=hashlib.sha256(html).hexdigest(),
        title_sha256=hashlib.sha256(title.encode()).hexdigest(),listing_style_h1_sha256=hashlib.sha256(raw_title.encode()).hexdigest(),publication_at_msk_candidates=indexed,body_publication_raw=body_raw,publication_day=publication_day,known_from_date=known,
        message_function=function,message_function_raw=functions,title_function=title_function,status_raw=statuses,cancellation_scope=cancellation_scope,
        previous_messages=values(r'предыдущее сообщение',general),retrospective=retrospective,upcoming_title=upcoming,has_results=results,
        planned_date_raw=planned,planned_dates=planned_dates,actual_date_raw=actual,actual_dates=actual_dates,meeting_dates=meeting_dates,
        fixation_raw=values(r'^Дата (?:и время )?фиксации(?: списка)?$'),form=values(r'^Форма проведения собрания$'),
        securities=security,attachments=attachments,flags=sorted(set(flags)),raw_action_fields=dict(fields),raw_message_fields=dict(general),raw_cancellation_fields=raw_sections.get('Параметры отмены',[]))


def index_metadata(ready):
    byid=defaultdict(list);source=[];selected_ids=set()
    for path in sorted((DOC/'index').glob('*/*.json')):
        obj=json.loads(path.read_text());source.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for row in obj.get('records',[]):
            value=row.get('dt') or row.get('publication_at_msk')
            if value:byid[int(row['id'])].append(value)
    for path in ready:
        if not 2014<=int(path.stem.split('_')[-1])<=2025:continue
        obj=json.loads(path.read_text());source.append(dict(path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for row in obj:
            selected_ids.add(int(row['id']))
            if row.get('dt'):byid[int(row['id'])].append(row['dt'])
    return {i:dict(publication_at_msk_candidates=sorted(set(ds)),selected_meeting_candidate=i in selected_ids) for i,ds in byid.items()},source


def audit():
    mapping={r['isin']:r['ticker'] for r in csv.DictReader((OUT/'region_isin17.csv').open())}
    ready=tuple(p for p in sorted(DOC.glob('manifest_*.json')) if 2014<=int(p.stem.split('_')[-1])<=2025);ready_years={int(p.stem.split('_')[-1]) for p in ready}
    metadata,index_sources=index_metadata(ready);records=[];manifest=[];seen={};conflicts=[]
    for cache in CACHES:
        for year in range(2014 if 2014 in ready_years else 2015,2026):
            if cache==CACHES[1] and year not in ready_years:continue
            for path in sorted((cache/str(year)).glob('*.html')):
                if not path.stem.isdigit():continue
                raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest();ident=int(path.stem)
                manifest.append(dict(path=str(path.relative_to(ROOT)),news_id=ident,sha256=sha,cache_year=year))
                if (ident,sha) in seen:seen[ident,sha].append(str(path.relative_to(ROOT)));continue
                seen[ident,sha]=[str(path.relative_to(ROOT))]
                parsed=parse(raw,ident,mapping,metadata.get(ident),candidate=metadata.get(ident,{}).get('selected_meeting_candidate',False))
                if parsed:records.append(parsed)
    for row in records:row['cache_paths']=seen[row['news_id'],row['html_sha256']]
    variants=defaultdict(set)
    for row in manifest:variants[row['news_id']].add(row['sha256'])
    conflicts=[i for i,hashes in variants.items() if len(hashes)>1]
    for row in records:
        if row['news_id'] in conflicts:row['flags'].append('different_html_same_news_id')
    (OUT/'meetings_records.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records))
    (OUT/'meetings_input_manifest.json').write_text(json.dumps(dict(html=manifest,index=index_sources,identity=dict(path=str((OUT/'region_isin17.csv').relative_to(ROOT)),sha256=hashlib.sha256((OUT/'region_isin17.csv').read_bytes()).hexdigest())),ensure_ascii=False,indent=2)+'\n')
    coverage=[];by_record={(r['news_id'],r['html_sha256']):r for r in records}
    for path in ready:
        year=int(path.stem.split('_')[-1])
        if not 2014<=year<=2025:continue
        expected=json.loads(path.read_text());missing=[];unparsed=[];publication_conflicts=[];title_mismatches=[];raw_title_mismatches=[]
        for item in expected:
            key=int(item['id']),item['sha256']
            if key not in seen:missing.append(key[0]);continue
            if key not in by_record:unparsed.append(key[0]);continue
            record=by_record[key]
            if item.get('dt','')[:10]!=record['publication_day']:publication_conflicts.append(key[0])
            if item.get('title_sha') and item['title_sha']!=record['title_sha256']:title_mismatches.append(key[0])
            if item.get('title_sha') and item['title_sha']!=record['listing_style_h1_sha256']:raw_title_mismatches.append(key[0])
        coverage.append(dict(year=year,expected_documents=len(expected),missing_html_ids=missing,not_primary_meet_ids=unparsed,publication_conflicts=publication_conflicts,normalized_h1_hash_differs=title_mismatches,listing_style_h1_hash_conflicts=raw_title_mismatches,title_hash_scope='Index uses join(stripped_strings), preserving internal newlines. This is checked against primary h1 before whitespace normalization.',sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (OUT/'meetings_manifest_coverage.json').write_text(json.dumps(coverage,ensure_ascii=False,indent=2)+'\n')
    flags=Counter(flag for row in records for flag in row['flags']);byyear=Counter(row['publication_day'][:4] or 'missing' for row in records)
    expected_ids={int(r['id']) for path in ready for r in json.loads(path.read_text())}
    unlisted=sorted({r['news_id'] for r in records if set(r['primary_code'])&{'MEET','XMET'} and r['news_id'] not in expected_ids})
    report=dict(status='PARSED_ALL_MANIFESTS' if ready_years==set(range(2014,2026)) else 'PARSED_PARTIAL_MANIFESTS',missing_years=sorted(set(range(2014,2026))-ready_years),unlisted_cached_primary_meeting_ids=unlisted,unique_parsed_documents=len(records),primary_meeting_documents=sum(bool(set(r['primary_code'])&{'MEET','XMET'}) for r in records),all_cached_documents=len(manifest),
        primary_codes=dict(Counter(code for row in records for code in row['primary_code'])),by_publication_year=dict(sorted(byyear.items())),
        target_ordinary_documents=sum(any(s['target_ordinary'] for s in r['securities']) for r in records),
        retrospective_documents=sum(r['retrospective'] for r in records),cancellation_documents=sum(bool(r['cancellation_scope']) for r in records),
        flags=dict(flags),conflicting_html_ids=conflicts,meeting_manifests_ready=[p.name for p in ready],
        ready_manifest_coverage=coverage,no_network=True,no_predictions=True,all_documents_retained_including_missing_dates=True)
    (OUT/'meetings_CHECK.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':audit()
