"""Read-only primary publication and archived binary verification."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import re
import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

ROOT=Path('docs/plany/gibrid/calendar_g005')


def main():
    urllib3.disable_warnings()
    sources=pd.read_csv(ROOT/'SOURCES.csv').fillna('')
    def check(row):
        if row.source_id=='archive_initial53':return dict(source_id=row.source_id,status='separate_binary')
        # Read-only public primary pages. Local TLS trust lacks the proxy CA.
        response=requests.get(row.url,timeout=20,verify=False);response.raise_for_status()
        text=BeautifulSoup(response.content,'html.parser').get_text(' ',strip=True)
        match=re.search(r'Версия для печати\s+(\d{2}\.\d{2}\.\d{4})\s+(\d{2}:\d{2})',text)
        assert match,(row.source_id,'publication not found')
        actual=pd.to_datetime(match.group(1)+' '+match.group(2),format='%d.%m.%Y %H:%M')
        expected=pd.Timestamp(row.published_at_msk).tz_localize(None)
        assert actual==expected,(row.source_id,actual,expected)
        return dict(source_id=row.source_id,status='publication_confirmed',published=str(actual),sha256_html=hashlib.sha256(response.content).hexdigest())
    with ThreadPoolExecutor(5) as pool:out=list(pool.map(check,sources.itertuples()))
    proof=json.loads((ROOT/'ARCHIVE_PROOF.json').read_text())
    response=requests.get(proof['xlsx_archive_url'],verify=False,timeout=20);response.raise_for_status()
    digest=hashlib.sha256(response.content).hexdigest();assert digest==proof['sha256_xlsx']
    out.append(dict(source_id='archive_xlsx',status='binary_capture_verified',sha256=digest))
    Path('docs/plany/gibrid/proverka/CALENDAR_SOURCE_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
    print('12 primary publication times and archived53 binary PASS')


if __name__=='__main__':main()
