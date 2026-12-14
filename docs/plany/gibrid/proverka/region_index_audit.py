"""Independent consistency checks of the supplied REGION JSON indexes, no HTTP."""
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import hashlib
import json
import re


def audit(folder,raw,mapping):
    groups={};identities={};results=[];year=folder.name
    for prefix,term in [('div','дивиденд'),('dvca','DVCA')]:
        files=sorted(folder.glob(prefix+'_*.json'));assert files,'Missing query index'
        pages=[int(re.search(r'_(\d+)\.json$',p.name)[1]) for p in files]
        entries=[];expected=set()
        for path in files:
            data=json.loads(path.read_text());query=parse_qs(urlparse(data['url']).query)
            assert query['y']==[year] and query['q']==[term]
            expected.add(int(data['links_to']));entries+=data['records']
            assert re.fullmatch('[0-9a-f]{64}',data['sha256'])
            for row in data['records']:
                assert row['dt'].startswith(year+'-')
                ident=int(row['id'])
                if ident in identities:assert identities[ident]['dt']==row['dt']
                identities[ident]=row
        assert expected=={len(files)} and pages==list(range(1,len(files)+1))
        times=[r['dt'] for r in entries];assert times==sorted(times,reverse=True)
        ids={int(r['id']) for r in entries};assert len(ids)==len(entries)
        groups[prefix]=ids
        results.append(dict(year=year,query=prefix,pages=len(files),records=len(entries),unique_ids=len(ids),pagination_contiguous=True,dates_descending=True))
    selected={i for i,r in identities.items() if set(r.get('symbols',[]))&set(mapping.values()) or set(r.get('isin',[]))&set(mapping)}
    files={int(p.stem) for p in raw.glob('*.html')};assert selected==files,'Incomplete or extra source HTML versus selected index IDs'
    for r in results:r.update(union_records=len(identities),query_overlap=len(groups['div']&groups['dvca']),selected_html=len(selected),exact_selected_download_set=True)
    return results
