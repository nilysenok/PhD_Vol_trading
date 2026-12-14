"""Repeatable local audit for each completed meetings manifest/READ year."""
from pathlib import Path
from collections import defaultdict,Counter
import csv
import hashlib
import json
import re
from urllib.parse import urlparse,parse_qs
import meetings_parser as parser


def audit(year,inputs_only=False):
    year=int(year);assert 2014<=year<=2025
    manifest_path=parser.DOC/f'manifest_{year}.json';read_path=parser.DOC/f'READ_{year}.csv'
    expected=json.loads(manifest_path.read_text());mapping={r['isin']:r['ticker'] for r in csv.DictReader((parser.OUT/'region_isin17.csv').open())}
    expected_ids={int(r['id']) for r in expected};assert len(expected_ids)==len(expected)
    pages=defaultdict(list);page_dates=defaultdict(list);index=defaultdict(list);selected=set();index_hashes=[]
    for path in sorted((parser.DOC/f'index/{year}').glob('*.json')):
        obj=json.loads(path.read_text());q=parse_qs(urlparse(obj['url']).query)
        code=q['q'][0];assert code in ('MEET','XMET') and q['y']==[str(year)]
        page=int(path.stem.split('_')[-1]);assert int(q.get('PAGEN_1',[1])[0])==page,(path,'URL_page')
        pages[code].append((page,int(obj['links_to']),len(obj['records'])))
        index_hashes.append(dict(path=str(path.relative_to(parser.ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        dts=[r['dt'] for r in obj['records']];page_dates[code].append((page,dts));assert dts==sorted(dts,reverse=True),(path,'page_not_descending')
        for r in obj['records']:
            assert r['dt'].startswith(str(year)+'-');index[int(r['id'])].append(r)
            if set(r.get('isin',[]))&set(mapping) or r.get('symbols'):selected.add(int(r['id']))
    assert set(pages)=={'MEET','XMET'}
    pagination={}
    for code,items in pages.items():
        maximum=max(r[1] for r in items);actual=sorted(r[0] for r in items)
        assert actual==list(range(1,maximum+1)),(code,actual,maximum)
        all_dates=[dt for _,part in sorted(page_dates[code]) for dt in part]
        assert all_dates==sorted(all_dates,reverse=True),(code,'cross_page_date_order')
        pagination[code]=dict(pages=maximum,records=sum(r[2] for r in items))
    assert selected==expected_ids,dict(missing=sorted(selected-expected_ids),extra=sorted(expected_ids-selected))
    actual_rows=list(csv.DictReader(read_path.open())) if read_path.exists() and not inputs_only else [];actual={}
    for r in actual_rows:
        key=int(r['id']),r['ticker'],r['isin'];assert key not in actual,(key,'duplicate_READ');actual[key]=r
    own={};records=[];source_hashes=[]
    for meta in expected:
        ident=int(meta['id']);time=meta['dt'];assert len({r['dt'] for r in index[ident]})==1,(ident,'index_time_conflict')
        assert {r['dt'] for r in index[ident]}=={time}
        paths=[cache/str(year)/f'{ident}.html' for cache in parser.CACHES];paths=[p for p in paths if p.exists()]
        assert paths,(ident,'missing_HTML')
        variants={hashlib.sha256(p.read_bytes()).hexdigest() for p in paths};assert variants=={meta['sha256']},(ident,variants)
        raw=paths[0].read_bytes();record=parser.parse(raw,ident,mapping,dict(publication_at_msk_candidates=[time]),candidate=True);assert record
        assert record['listing_style_h1_sha256']==meta['title_sha'],(ident,'listing_title_vs_raw_h1_hash')
        assert len({r['title_sha'] for r in index[ident]})==1,(ident,'index_title_conflict')
        assert len(record['primary_code'])<=1 and len(record['reference'])<=1,(ident,'ambiguous_primary_action')
        assert 'body_index_publication_mismatch' not in record['flags'],ident
        assert not set(record['flags'])&{'unhandled_meeting_date_label','cancellation_recall_requires_manual_review'},(ident,record['flags'])
        records.append(record);source_hashes.append(dict(id=ident,sha256=meta['sha256'],paths=[str(p.relative_to(parser.ROOT)) for p in paths]))
        plan=record['planned_dates'];fact=record['actual_dates'];assert len(plan)<=1 and len(fact)<=1,(ident,plan,fact)
        cancel=bool(record['cancellation_scope']=='event')
        is_meeting=bool(set(record['primary_code'])&{'MEET','XMET'})
        status=('cancel' if cancel else 'fact' if fact else 'plan' if plan else 'other') if is_meeting else 'other'
        targets=[s for s in record['securities'] if s['target_ordinary']]
        if not targets and is_meeting:status='security'
        targets=targets or [dict(ticker='',isin='')]
        for sec in targets:
            key=ident,sec['ticker'],sec['isin'];own[key]=dict(id=str(ident),time=time,known=record['known_from_date'],ticker=sec['ticker'],isin=sec['isin'],code=record['primary_code'][0] if record['primary_code'] else '',ref='|'.join(record['reference']),plan=plan[0] if plan else '',fact=fact[0] if fact else '',status=status,cancel=str(int(cancel)),url=f'https://www.region-dk.ru/news/{ident}/',sha256=meta['sha256'])
    mismatches=[]
    if not inputs_only:
        mismatches += [dict(key=list(key),difference='missing_READ',independent=own[key]) for key in sorted(set(own)-set(actual))]
        mismatches += [dict(key=list(key),difference='extra_READ',author=actual[key]) for key in sorted(set(actual)-set(own))]
    compared=0
    if not inputs_only:
        for key in sorted(set(own)&set(actual)):
            for field,value in own[key].items():
                compared+=1
                if value!=actual[key][field]:mismatches.append(dict(key=list(key),field=field,independent=value,author=actual[key][field]))
    if own:
        with (parser.OUT/f'meetings_INDEPENDENT_{year}.csv').open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(next(iter(own.values()))));writer.writeheader();writer.writerows(own.values())
    (parser.OUT/f'meetings_MISMATCH_{year}.json').write_text(json.dumps(mismatches,ensure_ascii=False,indent=2)+'\n')
    assert not mismatches,(year,mismatches)
    byref=defaultdict(list)
    for record in records:
        if not set(record['primary_code'])&{'MEET','XMET'}:continue
        for sec in record['securities']:
            if sec['target_ordinary']:
                for ref in record['reference']:byref[sec['ticker'],sec['isin'],ref].append(record)
    groups=[]
    for (ticker,isin,ref),entries in sorted(byref.items()):
        entries={r['news_id']:r for r in entries};ordered=sorted(entries.values(),key=lambda r:(r['publication_day'],r['news_id']))
        plans=sorted({d for r in ordered for d in r['planned_dates']});facts=sorted({d for r in ordered for d in r['actual_dates']})
        groups.append(dict(ticker=ticker,isin=isin,ref=ref,ids=[r['news_id'] for r in ordered],planned_dates=plans,actual_dates=facts,
            cancelled_ids=[r['news_id'] for r in ordered if r['cancellation_scope']=='event'],date_changed=len(plans)>1))
    report=dict(status='INPUT_PASS_AWAIT_READ' if inputs_only else 'PASS',year=year,manifest_documents=len(expected),READ_rows=len(actual),compared_fields=compared,pagination=pagination,
        non_meeting_or_unresolved_candidate_count=sum(not bool(set(r['primary_code'])&{'MEET','XMET'}) for r in records),non_meeting_or_unresolved_candidates=[dict(id=r['news_id'],codes=r['primary_code'],flags=r['flags'],attachments=r['attachments']) for r in records if not set(r['primary_code'])&{'MEET','XMET'}],index_repeated_ids={str(i):len(rows) for i,rows in index.items() if len(rows)>1},distinct_corporate_action_groups=len(groups),groups_with_repeated_messages=sum(len(r['ids'])>1 for r in groups),
        groups_with_changed_plan_date=[r for r in groups if r['date_changed']],cancellations=[r for r in groups if r['cancelled_ids']],
        MTSS_groups=[r for r in groups if r['ticker']=='MTSS'],index_sha256=index_hashes,html_sha256=source_hashes,
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),READ_sha256=hashlib.sha256(read_path.read_bytes()).hexdigest() if read_path.exists() and not inputs_only else '',
        limitation='Pagination verifies saved JSON summaries, not independently reconstructed original listing HTML; no completeness claim outside one depositary.')
    (parser.OUT/f'meetings_CHECK_{year}{"_INPUT" if inputs_only else ""}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (parser.OUT/f'meetings_GROUPS_{year}.json').write_text(json.dumps(groups,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('index_sha256','html_sha256','MTSS_groups','non_meeting_or_unresolved_candidates')},ensure_ascii=False))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('years',nargs='+',type=int);cli.add_argument('--inputs-only',action='store_true');args=cli.parse_args()
    for year in args.years:audit(year,args.inputs_only)
