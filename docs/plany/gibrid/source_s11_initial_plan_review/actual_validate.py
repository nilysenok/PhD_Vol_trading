"""Minimal independent frozen-six-document qualification; no network or market data."""
from pathlib import Path
from hashlib import sha256
from email.parser import BytesParser
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,json,re
from docs.plany.gibrid.source_s11_initial_plan import guard as G
from .actual_parse import parse
HERE=Path(__file__).resolve().parent

def digest(value):return sha256(value).hexdigest()
def headers(raw,body):
    assert len(raw)<=64000 and len(body)<=1000000
    first,rest=raw.split(b'\n',1);assert re.match(rb'HTTP/1\.[01] 200(?:\s|$)',first)
    message=BytesParser().parsebytes(rest);types=message.get_all('Content-Type',[]);assert len(types)==1 and types[0].lower().startswith('text/html')
    length=message.get_all('Content-Length',[]);assert len(length)<=1
    if length:assert int(length[0])==len(body)
    encoding=message.get('Content-Encoding','identity');assert encoding.lower()=='identity'
    return types[0]

def validate(root_authorized=False):
    if root_authorized is not True:raise PermissionError('explicit root source-validation command required')
    permit=G.authorize();source=G.HERE;manifest_path=source/'work/manifest.json';G.frozen(manifest_path)
    manifest=json.loads(manifest_path.read_text());assert manifest['scope']==G.SCOPE and manifest['permit']==permit and manifest['GET_attempts']==6 and manifest['collection_complete'] is True
    assert manifest['source_admitted'] is False and manifest['model_features'] is False and manifest['price_RV_Y_reads']==manifest['fit']==manifest['metrics']==0 and manifest['first_delivery_claim'] is False
    docs=permit['documents'];assert [d['plan_year'] for d in docs]==list(range(2014,2020)) and len(manifest['records'])==6
    marker=HERE/'ACTUAL_VALIDATION_INTENT.json'
    with marker.open('xb') as stream:stream.write((json.dumps(dict(scope=G.SCOPE,manifest_sha256=G.digest(manifest_path),code_lock_sha256=permit['code_lock_sha256']),sort_keys=True)+'\n').encode())
    records={r['plan_year']:r for r in manifest['records']};assert set(records)==set(range(2014,2020));bodies=[];total=0
    for number,doc in enumerate(docs,1):
        year=doc['plan_year'];record=records[year];assert record['file']==f'{year}.json' and record['intervals']==9
        parsed_path=source/'work'/record['file'];G.frozen(parsed_path);assert G.digest(parsed_path)==record['sha256'];primary=json.loads(parsed_path.read_text())
        request_path=source/'work'/f'REQUEST_{number}.json';G.frozen(request_path);request=json.loads(request_path.read_text());assert request['number']==number and request['method']=='GET' and request['url']==doc['url'] and request['auth']==request['redirects']==request['retry']==False
        body=(source/'raw'/f'{year}.body').read_bytes();raw_headers=(source/'raw'/f'{year}.headers').read_bytes()
        assert digest(body)==record['body_sha256']==primary['body_sha256'] and digest(raw_headers)==record['header_sha256']==primary['header_sha256']
        assert len(body)==record['body_bytes']==primary['body_bytes'];total+=len(body);bodies.append((doc,primary,body,raw_headers))
    assert total==manifest['body_bytes'] and total<=6000000;checked=[]
    for doc,primary,body,raw_headers in bodies:
        content_type=headers(raw_headers,body);own=parse(body,doc);assert primary['http_status']==200 and primary['content_type']==content_type and primary['url']==doc['url']
        for field in ('plan_year','stated_publication_date','last_update','publication_instruction','publication_precision'):assert own[field]==primary[field],field
        assert len(primary['intervals'])==9
        for a,b in zip(own['intervals'],primary['intervals']):
            assert all(a[k]==b[k] for k in ('start','end','precision','future_statement_time')) and re.sub(r'\s','',a['announced_text'])==re.sub(r'\s','',b['announced_text'])
        assert re.sub(r'\s','',own['source_text'])==re.sub(r'\s','',primary['source_text'])
        assert primary['source_status']=='PENDING_INDEPENDENT_VALIDATION' and primary['available_from_kind']=='CONDITIONAL_PLAN_YEAR_JAN1_09_MOSCOW' and primary['eligible_origin_year']==doc['plan_year'] and primary['eligible_from']==f"{doc['plan_year']}-01-01T09:00:00 Europe/Moscow"
        assert primary['actual_first_delivery'] is None and primary['historical_bytes_certified']==primary['latest_actual_schedule']==primary['no_event_claim']==False
        eligible=datetime(doc['plan_year'],1,1,9,tzinfo=ZoneInfo('Europe/Moscow'))
        checked.append(dict(plan_year=doc['plan_year'],body_sha256=digest(body),header_sha256=digest(raw_headers),intervals=9,publication_precision=own['publication_precision'],conditional_eligible_local=eligible.isoformat(),actual_first_delivery=None))
    return dict(passed=True,scope=G.SCOPE,source_bytes_headers_grammar_verified=True,documents=6,planned_intervals=54,conditional_clock_only=True,historical_PIT_proven=False,actual_first_delivery_proven=False,latest_actual_calendar=False,no_event_claim=False,records=checked,manifest_sha256=G.digest(manifest_path),network_requests_by_validator=0,model_features_allowed=False,price_RV_Y_reads=0,fit=0,metrics=0)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root-authorized',action='store_true');args=parser.parse_args();result=validate(args.root_authorized)
    with (HERE/'ACTUAL_VALIDATION.json').open('x') as stream:json.dump(result,stream,sort_keys=True,indent=2);stream.write('\n')
    print('PASS independent six-document conditional source qualification; no model/market data')
if __name__=='__main__':main()
