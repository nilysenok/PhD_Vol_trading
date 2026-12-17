"""Minimal independent validator tests: invented six bodies, no dataset reads."""
from datetime import date,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from . import actual_parse as P,actual_validate as V

def body(doc):
    year=doc['plan_year'];pub=date.fromisoformat(doc['stated_publication_date']);stamp=f'{P.MONTHS[pub.month-1]} {pub.day}, {pub.year}'
    dates=[date(year,m,d) for m,d in [(1,31),(3,12),(4,20),(6,15),(7,20),(9,18),(11,6),(12,15)]]+[date(year+1,1,25)]
    rows=[]
    for i,a in enumerate(dates):
        b=a+timedelta(days=1);end=(P.MONTHS[b.month-1]+' ' if b.month!=a.month else '')+str(b.day);suffix=', '+str(a.year) if i==8 else ''
        rows.append(f'{P.MONTHS[a.month-1]} {a.day}-{end}{suffix} ({P.WEEK[a.weekday()]}-{P.WEEK[b.weekday()]})')
    return ('<html><h1>Press Release</h1><p>'+stamp+'</p><p>For immediate release</p><p>Its tentative meeting schedule for '+str(year)+':</p>'+''.join('<p>'+row+'</p>' for row in rows)+'<p>Conference wording remains as announced.</p><p>Last Update: '+stamp+'</p></html>').encode()
def check():
    with patch.object(V.G,'authorize',side_effect=AssertionError('metadata before default denial')):
        try:V.validate()
        except PermissionError:pass
        else:raise AssertionError('missing explicit command allowed')
    docs=V.G.universe()['documents'];negative=0
    for doc in docs:
        raw=body(doc);own=P.parse(raw,doc);assert len(own['intervals'])==9 and own['intervals'][0]['end']==f"{doc['plan_year']}-02-01" and own['intervals'][-1]['start'].startswith(str(doc['plan_year']+1)) and own['publication_precision']=='DATE_ONLY'
        for bad in [raw.replace(b'January 31-February 1',b'January 31-February 2'),raw.replace(b'Last Update:',b'Last Changed:'),raw+raw]:
            try:P.parse(bad,doc)
            except (AssertionError,ValueError):negative+=1
            else:raise AssertionError('bad grammar accepted')
    with TemporaryDirectory() as temp:
        source=Path(temp)/'source';work=source/'work';rawdir=source/'raw';review=Path(temp)/'review';work.mkdir(parents=True);rawdir.mkdir();review.mkdir()
        permit=dict(scope=V.G.SCOPE,documents=docs,code_lock_sha256='FAKE');records=[];total=0
        for number,doc in enumerate(docs,1):
            year=doc['plan_year'];raw=body(doc);headers=b'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: '+str(len(raw)).encode()+b'\r\nSet-Cookie: PRIVATE_MOCK\r\n\r\n';total+=len(raw)
            primary=P.parse(raw,doc);primary.update(url=doc['url'],body_sha256=V.digest(raw),header_sha256=V.digest(headers),body_bytes=len(raw),http_status=200,content_type='text/html',source_status='PENDING_INDEPENDENT_VALIDATION',available_from_kind='CONDITIONAL_PLAN_YEAR_JAN1_09_MOSCOW',eligible_origin_year=year,eligible_from=f'{year}-01-01T09:00:00 Europe/Moscow',actual_first_delivery=None,historical_bytes_certified=False,latest_actual_schedule=False,no_event_claim=False)
            path=work/f'{year}.json';path.write_text(json.dumps(primary));(rawdir/f'{year}.body').write_bytes(raw);(rawdir/f'{year}.headers').write_bytes(headers)
            (work/f'REQUEST_{number}.json').write_text(json.dumps(dict(number=number,method='GET',url=doc['url'],auth=False,redirects=False,retry=False)))
            records.append(dict(plan_year=year,file=path.name,intervals=9,sha256=V.G.digest(path),body_sha256=V.digest(raw),header_sha256=V.digest(headers),body_bytes=len(raw)))
        (work/'manifest.json').write_text(json.dumps(dict(scope=V.G.SCOPE,permit=permit,records=records,GET_attempts=6,collection_complete=True,source_admitted=False,model_features=False,price_RV_Y_reads=0,fit=0,metrics=0,first_delivery_claim=False,body_bytes=total)))
        with patch.object(V.G,'HERE',source),patch.object(V,'HERE',review),patch.object(V.G,'authorize',return_value=permit),patch.object(V.G,'frozen'):
            result=V.validate(True);assert result['passed'] and result['planned_intervals']==54 and result['historical_PIT_proven'] is False and result['model_features_allowed'] is False and result['network_requests_by_validator']==0
    return dict(passed=True,fake_documents=6,rows=54,invalid_grammars=negative,default_before_reads=True,actual_HTTP=0,actual_source_bytes=0)
if __name__=='__main__':print(check())
