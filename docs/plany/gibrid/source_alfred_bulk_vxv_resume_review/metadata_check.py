"""Actual authorized VXV ZIP metadata only; CSV rows never decoded or parsed."""
from pathlib import Path
from hashlib import sha256
import io,json,zipfile,csv,re,stat
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
PILOT=ROOT/'source_alfred_bulk_vxv_pilot';RESUME=ROOT/'source_alfred_bulk_vxv_resume'
EXPECTED='83926c51f4721a8456b995340cc7abe12624c32e9a670571881341624ef34a0e'

def check():
    m=json.loads((RESUME/'resume_metadata.json').read_text());raw=(RESUME/'local_raw/2.body').read_bytes()
    assert len(raw)==5153 and sha256(raw).hexdigest()==EXPECTED==m['zip_sha256']
    assert m['passed'] and m['new_HTTP_requests']==1 and m['request_count_total']==2
    assert [r['method'] for r in m['requests']]==['GET','POST'] and m['requests'][1]['status']==200
    assert m['aggregate_observed_body_bytes']==282102+len(raw)==287255
    stop=(PILOT/'download_metadata.json').read_bytes();assert sha256(stop).hexdigest()=='079cd7f9ff92b020700fb742a990b5866145c3274fad76fbcd6cedadf2774db8'
    assert not json.loads(stop)['passed']
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        members=z.infolist();assert len(members)==2 and sum(x.file_size for x in members)==18658
        assert {x.filename for x in members}=={'README.txt','vintages_starting_2014-06-07.csv'}
        for item in members:assert not item.flag_bits&1 and not stat.S_ISLNK(item.external_attr>>16)
        assert z.testzip() is None  # CRC-only opaque decompression; no CSV row decoding.
        readme=z.read('README.txt').decode('utf-8-sig');assert sha256(readme.encode()).hexdigest()==m['readme_sha256']
        assert 'Series ID: VXVCLS' in readme and 'Output Format: Observations by Vintage Date, All Observations' in readme
        assert re.search(r'^Units\s*\nIndex\s',readme,re.M) and re.search(r'^Frequency\s*\nDaily, Close\s',readme,re.M)
        dates=re.findall(r'\b\d{4}-\d{2}-\d{2}\b',readme.split('Vintage Dates Specified:',1)[1]);assert dates==['2014-06-07','2018-01-03']
        with z.open('vintages_starting_2014-06-07.csv') as stream:header=stream.readline(4097)
        assert len(header)<=4096 and next(csv.reader([header.decode('utf-8-sig').strip()]))==m['csv_header']==['observation_date','VXVCLS_20140607','VXVCLS_20180103']
    result=dict(passed=True,schema_only=True,HTTP_requests=0,numeric_rows_decoded=False,numeric_values_parsed=False,source_model_admission=False,predictor_admission=False,final_admission=False,ZIP_sha256=EXPECTED,ZIP_bytes=5153,Index=True,Daily_Close=True,FULL_snapshot=True,exact_two_vintages=True,original_STOP_retained=True)
    (HERE/'metadata_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS actual VXV metadata only; CSV numeric rows not decoded/parsed; no HTTP')

if __name__=='__main__':check()
