"""Independent actual ZIP metadata-only replay. No HTTP, CSV-row or numeric parser."""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import csv,json,re,socket,sys
from unittest.mock import patch
from ..source_alfred_bulk_pilot import contract as C
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent/'source_alfred_bulk_pilot'
ZIP_SHA='9770f550c0f0f95134801f62fc0d2b2fd3cfda3d2f58c742da78f3d2a5a7c306'


def verify():
    attempt=ROOT/'download_metadata.json';receipt=json.loads(attempt.read_text())
    assert receipt['passed'] is False and receipt['numeric_values_parsed'] is False
    assert receipt['error_reason']=='explicit README vintage section required'
    assert receipt['request_count']==2 and [r['status'] for r in receipt['requests']]==[200,200]
    assert [r['method'] for r in receipt['requests']]==['GET','POST']
    body=(ROOT/'local_raw/2.body').read_bytes();assert len(body)==5282 and sha256(body).hexdigest()==ZIP_SHA
    assert receipt['requests'][1]['body_sha256']==ZIP_SHA
    sent=json.loads((ROOT/'local_raw/2.request.json').read_text())
    assert sent['url']==C.URL and sent['method']=='POST' and sent['payload_sha256']==sha256(C.payload()).hexdigest()
    with ZipFile(BytesIO(body)) as z:
        members=z.infolist();assert len(members)==2
        assert {m.filename for m in members}=={'README.txt','vintages_starting_2014-06-07.csv'}
        opaque={};total=0
        for m in members:
            with z.open(m) as stream:
                raw=stream.read(C.UNZIP_LIMIT-total+1);assert not stream.read(1)
            assert len(raw)==m.file_size;total+=len(raw);assert total<=C.UNZIP_LIMIT
            opaque[m.filename]=raw  # CRC checked; data bytes never decoded beyond first line.
    text=opaque['README.txt'].decode('utf-8-sig');lines=text.splitlines()
    assert re.search(r'^Series ID:\s*VIXCLS\s*$',text,re.M)
    assert re.search(r'^Output Format:\s*Observations by Vintage Date, All Observations\s*$',text,re.M)
    assert re.search(r'^Units\s*\nIndex\s+2014-04-17\s+Current\s*$',text,re.M)
    assert re.search(r'^Frequency\s*\nDaily, Close\s+2010-11-22\s+Current\s*$',text,re.M)
    start=[i for i,line in enumerate(lines) if line.strip()=='Vintage Dates Specified:']
    assert len(start)==1;vintages=[]
    for line in lines[start[0]+1:]:
        s=line.strip()
        if not s:continue
        if set(s)=={'-'}:
            if vintages:break
            continue
        assert re.fullmatch(r'\d{4}-\d{2}-\d{2}',s),'unexpected vintage-section metadata'
        vintages.append(s)
    assert vintages==['2014-06-07','2018-01-03']
    first=opaque['vintages_starting_2014-06-07.csv'].partition(b'\n')[0].decode('utf-8-sig').rstrip('\r')
    header=next(csv.reader([first]));assert header==['observation_date','VIXCLS_20140607','VIXCLS_20180103']
    primary=C.zip_metadata(body)
    assert primary['readme_vintages']==vintages and primary['csv_header']==header and primary['numeric_values_parsed'] is False
    schema=ROOT.parent/'source_alfred_bulk_schema/schema_metadata_v2.json'
    replay=json.loads(schema.read_text())
    assert replay['passed'] is True and replay['http_requests']==0 and replay['numeric_values_parsed'] is False
    assert replay['zip_sha256']==ZIP_SHA and replay['csv_header']==header and replay['readme_vintages']==vintages
    assert replay['uncompressed_bytes']==total and replay['first_stop_sha256']==sha256(attempt.read_bytes()).hexdigest()
    assert replay['original_STOP_retained'] is True
    return dict(passed=True,schema_only=True,network_requests=0,numeric_values_parsed=False,
        source_model_admission=False,predictor_admission=False,ZIP_sha256=ZIP_SHA,ZIP_bytes=5282,
        members={n:len(raw) for n,raw in opaque.items()},source_series='VIXCLS',original_units_label='Index',
        output_format='Observations by Vintage Date, All Observations',vintages=vintages,header=header,
        requested_observation_window=['2014-05-17','2018-01-03'],actual_row_window_verified=False,
        current_attribute_end_is_not_vintage=True,file_creation_is_not_historical_release=True,
        original_STOP_sha256=sha256(attempt.read_bytes()).hexdigest(),
        metadata_parser_sha256=sha256((ROOT/'contract.py').read_bytes()).hexdigest(),
        original_preparation_commit='ad4f871fb',primary_schema_sha256=sha256(schema.read_bytes()).hexdigest(),
        offline_numeric_parity_admission=False)


if __name__=='__main__':
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline only')):result=verify()
    p=HERE/'schema_validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: actual same ZIP exact2snapshot metadata only; numeric parity remains separate')
