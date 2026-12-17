"""Independent saved public form schema check. Never prints hidden values or sends POST."""
from pathlib import Path
from urllib.parse import urljoin
from bs4 import BeautifulSoup
import hashlib,json
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'source_alfred_bulk_real_form'
URL='https://alfred.stlouisfed.org/series/downloaddata?seid=VIXCLS'


def verify():
    p=SOURCE/'local_raw/response.body';raw=p.read_bytes()
    r=json.loads((SOURCE/'response.json').read_text())
    assert len(raw)==347459 and hashlib.sha256(raw).hexdigest()==r['body_sha256']
    assert r['url']==r['final_url']==URL and r['status']==200
    soup=BeautifulSoup(raw,'html.parser')
    forms=[f for f in soup.find_all('form') if f.find(attrs={'name':'form[file_type]'})]
    assert len(forms)==1;f=forms[0]
    assert f.get('method','get').lower()=='post' and urljoin(URL,f.get('action',''))==URL
    fields=f.find_all(['input','select','button','textarea']);named=[x.get('name') for x in fields if x.get('name')]
    expected={'form[units]','form[obs_start_date]','form[obs_end_date]','form[selected_vintage_dates][]',
        'form[entered_vintage_dates]','form[file_type]','form[file_format]','form[download_data]'}
    assert set(named)==expected and len(named)==len(expected)
    assert not any(x.get('type','').lower()=='hidden' for x in fields)
    for name,value in [('form[units]','lin'),('form[file_type]','2'),('form[file_format]','csv')]:
        options=f.find(attrs={'name':name}).find_all('option')
        assert value in {o.get('value') for o in options}
    vintages=f.find(attrs={'name':'form[selected_vintage_dates][]'})
    assert vintages.has_attr('multiple')
    return dict(passed=True,saved_form_sha256=r['body_sha256'],form_bytes=len(raw),
        exact_public_POST_form=True,API_or_token_fields=False,default_selected_options=sum(o.has_attr('selected') for o in vintages.find_all('option')),
        allowed_field_names=sorted(expected),HTTP_requests=0,form_submitted=False)


if __name__=='__main__':print(json.dumps(verify(),indent=2))
