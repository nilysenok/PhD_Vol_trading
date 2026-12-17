"""Independent fake-artifact end-to-end phase order. Actual CBOE bodies never open."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from hashlib import sha256
import json
from ..source_cboe_dated_close_dev import runner as M
from ..source_cboe_dated_close_dev.reader import Stop

def encoded(value):return (json.dumps(value,sort_keys=True)+'\n').encode()
def write(root,name,value):
    p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value);return sha256(value).hexdigest()

def setup(root):
    here=root/'DEV';here.mkdir();records=[];dates=[f'{y}-01-02' for y in range(2014,2019)];audited=[]
    for series in ('VIX','VIX3M'):
        raw=b'DATE,OPEN,HIGH,LOW,CLOSE\n12/31/2013,\xff,\xff,\xff,\xff\n'
        tokens=(b'1.2300',b'NA',b'0',b'-1',b'NaN') if series=='VIX' else (b'2',)*5
        for y,token in zip(range(2014,2019),tokens):raw+=f'01/02/{y},'.encode()+b'\xffOTHER,BAD,NaN,'+token+b'\n'
        raw+=b'01/01/2019,\xffUNREAD_FUTURE\nBAD_DATE,\xffUNREAD\n'
        body=f'docs/plany/gibrid/source_cboe_dated_close_pilot/work/local_raw/{series}.body';bodysha=write(root,body,raw)
        metadata=f'metadata/{series}.json';record=dict(accepted=True,series=series,response=dict(body_sha256=bodysha))
        metas=write(root,metadata,encoded(record));row=dict(series=series,body=body,body_sha256=bodysha,metadata_record=metadata,metadata_record_sha256=metas,DEV_rows=5,DEV_dates_sha256=sha256(json.dumps(dates).encode()).hexdigest())
        records.append(row);audited.append(dict(series=series,body_sha256=bodysha,metadata_record_sha256=metas))
    info=dict(prefix=['2014-01-01','2018-12-31'],source_records=records)
    for k,value in [('metadata_audit',dict(passed=True,actual_metadata_only=True,source_value_conversions=0,series=audited)),('pilot_run_result',{}),('discovery',{}),('scope_decision',{})]:
        name=k+'.json';info[k]=name;info[k+'_sha256']=write(root,name,encoded(value))
    (here/'INPUTS.json').write_bytes(encoded(info));return here,info

def check():
    with TemporaryDirectory() as tmp:
        root=Path(tmp);here,info=setup(root)
        with patch.object(M.A,'HERE',here),patch.object(M.A,'REPO',root),patch.object(M.A,'authorize',return_value={'inputs_sha256':'ARTIFICIAL'}):result=M.run(None)
        assert result['source_validation_completed'] is True and result['source_summary']['VIX']['all_rows_positive_finite'] is False
        assert result['source_summary']['VIX']['numeric_domain_ok'] is False and result['source_summary']['VIX3M']['all_rows_positive_finite'] is True
        assert result['prefix_counterfactuals']==3652 and not result['other_OHLC_decoded'] and not result['pre2014_or_post2018_CLOSE_decoded']
        public=(here/'ACTUAL_DEV_SOURCE_VALIDATION.json').read_text();assert 'UNREAD_FUTURE' not in public and '1.2300' not in public
    with TemporaryDirectory() as tmp:
        root=Path(tmp);here,info=setup(root);(root/info['source_records'][1]['body']).write_bytes(b'CORRUPTED_SECOND')
        with patch.object(M.A,'HERE',here),patch.object(M.A,'REPO',root),patch.object(M.A,'authorize',return_value={'inputs_sha256':'ARTIFICIAL'}),patch.object(M,'read_close_rows',side_effect=AssertionError('price parsed before second SHA')) as price:
            try:M.run(None)
            except Stop:pass
            else:raise AssertionError('changed second body accepted')
            price.assert_not_called();assert not (here/'ACTUAL_DEV_SOURCE_VALIDATION.json').exists()
    return dict(passed=True,artificial_two_body_pipeline=True,second_SHA_before_either_price_parser=True,all_statuses_retained=True,no_literal_prices_in_public=True,actual_CLOSE_numeric_reads=0,network_calls=0)
