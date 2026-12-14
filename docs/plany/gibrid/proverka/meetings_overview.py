"""Summarize only already independently audited meeting inventories."""
from collections import defaultdict,Counter
import csv
import hashlib
import json
from pathlib import Path
import meetings_parser as parser


def audit():
    summaries=[];allrows=[];missing=[]
    for year in range(2014,2026):
        path=parser.OUT/f'meetings_CHECK_{year}.json'
        if not path.exists():missing.append(year);continue
        check=json.loads(path.read_text());assert check['status']=='PASS'
        for name,field in [(f'manifest_{year}.json','manifest_sha256'),(f'READ_{year}.csv','READ_sha256')]:
            assert hashlib.sha256((parser.DOC/name).read_bytes()).hexdigest()==check[field],(year,'source changed after audit')
        rows=list(csv.DictReader((parser.OUT/f'meetings_INDEPENDENT_{year}.csv').open())) if check['READ_rows'] else []
        assert len(rows)==check['READ_rows'];allrows.extend(rows)
        summaries.append(dict(year=year,documents=check['manifest_documents'],fields=check['compared_fields'],
            primary_meeting_documents=sum(r['code'] in ('MEET','XMET') for r in rows),
            other_or_unresolved=sum(r['code'] not in ('MEET','XMET') for r in rows),groups=check['distinct_corporate_action_groups'],
            cancelled_groups=len(check['cancellations']),changed_plan_groups=len(check['groups_with_changed_plan_date'])))
    groups=defaultdict(list);identities=defaultdict(set)
    for row in allrows:
        identities[row['id']].add(row['time'])
        if row['code'] in ('MEET','XMET') and row['ticker'] and row['isin'] and row['ref']:groups[row['ticker'],row['isin'],row['ref']].append(row)
    assert all(len(times)==1 for times in identities.values()),'publication conflict across archive years'
    plans=[];cancellations=[]
    for key,rows in sorted(groups.items()):
        rows=sorted(rows,key=lambda r:(r['time'],int(r['id'])));values=sorted({r['plan'] for r in rows if r['plan']})
        item=dict(ticker=key[0],isin=key[1],ref=key[2],ids=[r['id'] for r in rows],planned_dates=values,
                  timeline=[{k:r[k] for k in ('id','time','known','code','plan','fact','status')} for r in rows])
        if len(values)>1:plans.append(item)
        if any(r['cancel']=='1' for r in rows):cancellations.append(item)
    result=dict(status='AUDITED_SAVED_INDEX_COMPLETE' if not missing else 'PARTIAL_AUDIT',missing_years=missing,
        years=summaries,documents=sum(r['documents'] for r in summaries),compared_fields=sum(r['fields'] for r in summaries),
        distinct_target_meeting_groups=len(groups),changed_plan_groups=plans,cancelled_groups=cancellations,
        no_predictions=True,scope='Only saved depositary JSON summaries and primary HTML. No claim of complete issuer calendar or archived listing HTML verification.')
    (parser.OUT/'meetings_OVERVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('changed_plan_groups','cancelled_groups')},ensure_ascii=False))


if __name__=='__main__':audit()
