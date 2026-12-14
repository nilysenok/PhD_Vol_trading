"""Independent DVCA inventory: one row per news ID and ordinary-share ISIN."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from bs4 import BeautifulSoup
import region_parser2019 as source

OUT=Path(__file__).parent


def lifecycle(html,title):
    soup=BeautifulSoup(html,'html.parser');tables=source.sections(soup);fields=defaultdict(list)
    for table in tables:
        for k,values in source.kv(table).items():fields[k]+=values
    # Formal function and cancellation of the underlying CA are distinct axes.
    raw=source.pick(fields,r'^Функция сообщения\s*:?$')
    formal='NEWM' if re.search('Новое сообщение',raw,re.I) else 'REPEAT' if re.search('Повторное сообщение',raw,re.I) else 'REPL' if re.search('замен|измен|исправ',raw,re.I) else 'CANC' if re.search('отмен|аннулир',raw,re.I) else ''
    text=source.norm(soup.get_text(' ',strip=True));types=sorted(set(re.findall(r'\bCS\d{3}\b',text)))
    reason=source.pick(fields,r'причин.*отмен')
    action='';evidence=''
    recall=re.search(r'(?:сообщени[еяю]|уведомлени[еяю])\s+об\s+отмене\s+корпоративного\s+действия.{0,150}(?:считать|признать)\s+недействительн',text,re.I)
    body_stop=re.search(r'прекращени[иея]\s+(?:с\s+(\d{1,2}\.\d{1,2}\.20\d{2})\s*г?\.?\s*)?(повторных\s+)?выплат[уы]?\s+дивиденд',text,re.I)
    if recall:action='RECALL_CANCELLATION';evidence='body:prior_cancellation_message_declared_invalid'
    elif 'CS391' in types:action='CANCEL_CA';evidence='body:CS391'
    elif reason:action='CANCEL_CA';evidence='body:cancellation_reason'
    elif re.search('отмен|аннулир',title,re.I):action='CANCEL_CA';evidence='title:cancellation'
    elif re.search('прекращ.*повторн.*выплат',title,re.I):action='STOP_REPEAT_PAYMENTS';evidence='title:termination_of_repeat_payments'
    elif re.search('прекращ.*выплат',title,re.I):action='STOP_PAYMENTS';evidence='title:termination_of_payments'
    elif body_stop:
        action='STOP_REPEAT_PAYMENTS' if body_stop[2] else 'STOP_PAYMENTS'
        evidence='body:dividend_payment_termination'+(';effective_from='+source.date(body_stop[1]) if body_stop[1] else '')
    elif re.search('измен|обновл|исправ',title,re.I):action='UPDATE';evidence='title:update'
    elif formal in ('REPL','REPEAT'):action=formal;evidence='body:formal_function'
    previous=source.pick(fields,r'^Предыдущее сообщение\s*:?$')
    msg=source.pick(fields,r'^Сообщение$')
    return dict(nsd_type='|'.join(types),nsd_message_no=re.sub(r'\D','',msg),formal_function_raw=raw,
        formal_function=formal,lifecycle_action=action,lifecycle_evidence=evidence,cancellation_reason=reason,
        previous_nsd_message_no=re.sub(r'\D','',previous))


def build(years):
    mapping=source.identities();rows=[];excluded=[]
    for year in years:
        path=OUT/f'region_parsed{year}.csv';assert path.exists(),'Year must first be fully independently parsed'
        raw=list(csv.DictReader(path.open()));byid={}
        for row in raw:byid.setdefault(int(row['news_id']),[]).append(row)
        for ident,parts in sorted(byid.items()):
            htmlpath=source.RAW.parent/str(year)/(str(ident)+'.html')
            html=htmlpath.read_bytes();soup=BeautifulSoup(html,'html.parser');title=source.norm(soup.find('h1').get_text(' ',strip=True)) if soup.find('h1') else ''
            life=lifecycle(html,title)
            for row in parts:
                observed=row['ca_type']=='DVCA';inferred=not row['ca_type'] and bool(re.search(r'\bDVCA\b',title))
                if not (observed or inferred):continue
                if row['isin'] not in mapping or row['security_code']=='TECS/DR':
                    excluded.append(dict(year=year,news_id=ident,isin=row['isin'],security_code=row['security_code'],reason='TECS/DR' if row['security_code']=='TECS/DR' else 'not_one_of_17_isin'));continue
                entry=dict(year=year,news_id=ident,ticker=mapping[row['isin']],isin=row['isin'],
                    publication_at_msk=row['publication_at_msk'],body_publication_date=row['body_publication_date'],
                    known_from_date_conservative=row['known_from_date_conservative'],ca_type='DVCA',type_evidence='body:DVCA' if observed else 'title:DVCA',
                    ca_reference=row['ca_reference'],security_code=row['security_code'],security_reference=row['security_reference'],
                    security_category=row['security_category'],record_date=row['record_date'],dps=row['amount'],currency=row['currency'],
                    fraction_denominator_raw=row['fraction_denominator_raw'],**life,flags=row['flags'],url=row['url'],html_sha256=row['html_sha256'])
                rows.append(entry)
    # Collapse only repetitions of the exact news+ISIN key, never lifetime CA messages.
    grouped=defaultdict(list)
    for row in rows:grouped[(row['news_id'],row['isin'])].append(row)
    result=[]
    for key,parts in grouped.items():
        codes=list(dict.fromkeys(r['security_code'] for r in parts))
        regular=[r for r in parts if r['security_code'] and not r['security_code'].endswith('/DR') and not r['fraction_denominator_raw']]
        unique_regular=len({r['security_code'] for r in regular})==1
        primary=regular[0] if unique_regular else parts[0]
        base=primary.copy();conflicts={}
        base['flags']='|'.join(sorted({flag for r in parts for flag in r['flags'].split('|') if flag}))
        for col in list(base):
            vals=list(dict.fromkeys(r[col] for r in parts))
            if len(vals)>1:
                if col in ('flags','fraction_denominator_raw'):continue
                if col in ('security_code','security_reference'):
                    base[col]=primary[col] if unique_regular else '|'.join(str(v) for v in vals);continue
                conflicts[col]=vals;base[col]=''
                base['flags']+='|conflicting_duplicate_'+col
        base['security_codes_json']=json.dumps(codes)
        base['security_references_json']=json.dumps(list(dict.fromkeys(r['security_reference'] for r in parts)))
        base['fraction_denominators_by_code_json']=json.dumps({r['security_code']:r['fraction_denominator_raw'] for r in parts},sort_keys=True)
        if len(parts)>1:base['flags']+='|same_news_same_isin_multiple_rows_no_sum'
        base['conflict_values_json']=json.dumps(conflicts,ensure_ascii=False,sort_keys=True) if conflicts else ''
        base['same_news_isin_rows']=len(parts);result.append(base)
    result.sort(key=lambda r:(r['publication_at_msk'],r['news_id'],r['isin']))
    history=defaultdict(list)
    for row in result:
        key=(row['ca_reference'],row['isin']);past=[r for r in history[key] if r['publication_at_msk']<row['publication_at_msk']] if row['ca_reference'] else []
        previous=past[-1] if past else None;changed=[];added=[];field_history={}
        for col in ('record_date','dps','currency'):
            known=next((r for r in reversed(past) if r[col]),None)
            if known:field_history[col]=dict(news_id=known['news_id'],value=known[col])
            if row[col] and known and row[col]!=known[col]:changed.append(col)
            if row[col] and not known:added.append(col)
        row['previous_observed_news_id']=previous['news_id'] if previous else ''
        row['prior_known_fields_json']=json.dumps(field_history,ensure_ascii=False,sort_keys=True) if field_history else ''
        row['observed_known_fields_changed']='|'.join(changed);row['observed_fields_added']='|'.join(added)
        old_dps=field_history.get('dps',{}).get('value','')
        row['zero_dps_current']=bool(row['dps'] and float(row['dps'])==0)
        row['is_implicit_withdrawal']=bool(row['zero_dps_current'] and old_dps and float(old_dps)>0)
        if row['is_implicit_withdrawal'] and row['lifecycle_action']!='CANCEL_CA':
            row['lifecycle_action']='ZERO_DPS_WITHDRAWAL';row['lifecycle_evidence']='body:zero_dps_after_prior_positive_DPS'
        if changed and not row['lifecycle_action']:
            row['lifecycle_action']='IMPLICIT_FIELD_UPDATE';row['lifecycle_evidence']='past_same_CA_ISIN:'+','.join(changed)
        row['is_ca_cancelled_by_this_notice']=row['lifecycle_action']=='CANCEL_CA'
        row['is_cancellation_recalled']=row['lifecycle_action']=='RECALL_CANCELLATION'
        recalled=next((r for r in reversed(past) if r['nsd_message_no']==row['previous_nsd_message_no'] and r['is_ca_cancelled_by_this_notice']),None) if row['is_cancellation_recalled'] else None
        row['recalled_cancel_news_id']=recalled['news_id'] if recalled else ''
        row['cancelled_or_zeroed_by_this_notice']=row['is_ca_cancelled_by_this_notice'] or row['is_implicit_withdrawal']
        row['payment_termination_notice']=row['lifecycle_action'] in ('STOP_PAYMENTS','STOP_REPEAT_PAYMENTS')
        if row['ca_reference']:history[key].append(row.copy())
    return result,excluded


def write(path,rows,check):
    import io
    cols=list(dict.fromkeys(k for r in rows for k in r));buf=io.StringIO();w=csv.DictWriter(buf,fieldnames=cols,lineterminator='\n');w.writeheader();w.writerows(rows)
    if check:assert path.read_text()==buf.getvalue()
    else:path.write_text(buf.getvalue())


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check',action='store_true')
    ap.add_argument('--year',type=int,choices=range(2022,2026));args=ap.parse_args()
    rows,excluded=build(range(2016,(args.year or 2021)+1))
    tag=f'{args.year}_{args.year}' if args.year else '2016_2021'
    if args.year:
        rows=[r for r in rows if r['year']==args.year];excluded=[r for r in excluded if r['year']==args.year]
    write(OUT/f'region_DVCA_{tag}.csv',rows,args.check)
    write(OUT/f'region_DVCA_excluded_{tag}.csv',excluded,args.check)
    print('DVCA unique ID+ISIN',len(rows),'excluded',len(excluded),'cancellations',sum(r['is_ca_cancelled_by_this_notice'] for r in rows))


if __name__=='__main__':main()
