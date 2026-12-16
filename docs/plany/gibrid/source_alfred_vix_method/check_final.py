"""Offline authentication of three attempted official documents; no network."""
from pathlib import Path
import hashlib,json
from bs4 import BeautifulSoup
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parent
ARCHIVE=ROOT.parent/'source_pit_835'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def text(p):
    s=BeautifulSoup(p.read_bytes(),'html.parser')
    for node in s(['script','style']):node.decompose()
    return ' '.join(s.stripped_strings)

def main():
    a=json.loads((ROOT/'manifest.json').read_text())
    b=json.loads((ROOT/'manifest_remaining2.json').read_text())
    c=json.loads((ROOT/'manifest_vix_retry.json').read_text())
    records=a['records']+b['records']+c['records']
    assert len(records)==4 and sum(r['bytes'] for r in records)<=2000000
    for r in records:
        p=ROOT/r['body'];assert sha(p)==r['sha256'] and p.stat().st_size==r['bytes']
        assert r['requested_url']==r['final_url']
        assert not any(k.lower() in ('set-cookie','set-cookie2') for k in r['headers'])
        expected='application/pdf' if p.suffix=='.pdf' else 'text/html'
        assert expected in r['content_type'].lower()
    assert records[0]['status']==502 and not records[0]['transport_pass']
    assert b['complete'] and all(r['status']==200 and r['transport_pass'] for r in b['records'])
    retry=c['records'][0]
    assert retry['status']==200 and retry['transport_pass'] and retry['attempt_number']==2
    assert retry['previous_failure_sha256']==records[0]['sha256']
    from datetime import datetime
    assert (datetime.fromisoformat(retry['started_utc'])-datetime.fromisoformat(records[0]['received_utc'])).total_seconds()>=60
    vix=text(ROOT/'bodies/VIXCLS_attempt2.html')
    assert 'Percent 2010-11-22 2014-04-16' in vix
    assert 'Index 2014-04-17' in vix
    assert 'Daily, Close 2010-11-22' in vix
    vxv=text(ROOT/'bodies/VXVCLS.html')
    assert 'CBOE S&P 500 3-Month Volatility Index' in vxv
    assert 'Units Index 2014-04-17' in vxv
    assert 'Frequency Daily, Close 2014-04-17' in vxv
    assert 'Seasonal Adjustment Not Seasonally Adjusted 2014-04-17' in vxv
    pdf=ROOT/'bodies/IC14-075.pdf';assert pdf.read_bytes().startswith(b'%PDF-')
    reader=PdfReader(str(pdf));assert len(reader.pages)==1
    body=' '.join(reader.pages[0].extract_text().split())
    for phrase in ('September 22, 2014','October 6, 2014','30-day expected volatility','SPX Weeklys'):
        assert phrase in body
    old=ARCHIVE/'method_20140408133724.html';old_text=text(old)
    assert 'multiply it by 100 to express the VVIX in percent' in old_text
    result=dict(passed=True,requests=4,bytes=sum(r['bytes'] for r in records),
        official_complete_bodies=3,failed_non_metadata=1,
        vxv_label_index_dailyclose_history_authenticated=True,
        vix_2014_weeklys_circular_body_authenticated=True,
        vix_unit_label_history_authenticated=True,
        old_vvix_faq_sha256=sha(old),vvix_percent_is_not_direct_vix_units_proof=True,
        first_historical_publication_timestamps_proven=False,
        source_model_admission=False,predictor_admission=False,
        network_requests_in_check=0)
    (ROOT/'validation_final.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
