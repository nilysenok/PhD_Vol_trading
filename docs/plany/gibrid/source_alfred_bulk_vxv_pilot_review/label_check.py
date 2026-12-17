"""Independent exact label delta plus stored actual-form metadata; HTTP0/numeric0."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
from urllib.parse import urljoin
import json,socket
from bs4 import BeautifulSoup
from ..source_alfred_bulk_vxv_pilot import contract as C
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;REPO=HERE.parents[3]

def check():
    with patch.object(socket.socket,'connect',side_effect=AssertionError('no HTTP in label review')):
        b=json.loads((BASE/'source_alfred_bulk_vxv_label/input_bindings.json').read_text())
        source=Path(C.__file__).read_bytes();old=source.replace(b"'lin', 'Index'",b"'lin', 'Levels'")
        assert source!=old and sha256(old).hexdigest()==b['original_contract_sha256']
        ns={};exec(compile(old,'pure_original_contract','exec'),ns)
        assert ns['payload']()==C.payload()
        html=(REPO/b['html_file']).read_bytes();stop=(REPO/b['first_stop_file']).read_bytes()
        assert sha256(html).hexdigest()==b['html_sha256'] and sha256(stop).hexdigest()==b['first_stop_sha256']
        original=json.loads(stop);assert original['passed'] is False and original['request_count']==1
        assert original['requests'][0]['method']=='GET' and original['requests'][0]['status']==200
        assert original['requests'][0]['bytes']==len(html)==282102
        try:ns['form_contract'](html)
        except AssertionError as error:assert str(error)=='required public mode/label drift'
        else:raise AssertionError('old label must retain original STOP')
        metadata=C.form_contract(html)
        soup=BeautifulSoup(html,'html.parser');forms=[f for f in soup.find_all('form') if f.find(attrs={'name':'form[download_data]'})]
        assert len(forms)==1;f=forms[0];assert f.get('method').lower()=='post' and urljoin(C.URL,f.get('action',''))==C.URL
        option=f.find(attrs={'name':'form[units]'}).find('option',attrs={'value':'lin'})
        assert option.get_text(' ',strip=True)=='Index'
        for field,value,label in [('form[file_type]','2','Observations by Vintage Date, All Observations'),('form[file_format]','csv','Zipped CSV')]:
            assert f.find(attrs={'name':field}).find('option',attrs={'value':value}).get_text(' ',strip=True)==label
        result=dict(passed=True,http_requests=0,numeric_values_parsed=False,payload_changed=False,original_STOP_preserved=True,actual_lin_label='Index',fresh_GET_only=True,POST_requests_observed=0,source_model_admission=False,predictor_admission=False,final_admission=False,contract_sha256=sha256(source).hexdigest(),html_sha256=b['html_sha256'],first_stop_sha256=b['first_stop_sha256'])
    (HERE/'label_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent VXV label-only delta/actual form/original STOP; HTTP0/numeric0')

if __name__=='__main__':check()
