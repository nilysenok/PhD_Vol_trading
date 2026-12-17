"""Independent public-form and opaque ZIP workflow fixtures. No HTTP/numeric parser."""
from io import BytesIO
from urllib.parse import parse_qs
import zipfile
from ..source_alfred_bulk_vxv_pilot import contract as C
from ..source_alfred_bulk_vxv_pilot.driver import workflow
from ..source_alfred_bulk_vxv_pilot.transport import Stop


def denied(fn):
    try:fn()
    except (AssertionError,ValueError,RuntimeError,zipfile.BadZipFile,Stop):return
    raise AssertionError('unsafe bulk request/artifact accepted')


def form():
    fields='<select name="form[units]"><option value="lin">Levels</option></select>'
    fields+='<input name="form[obs_start_date]"><input name="form[obs_end_date]">'
    fields+='<select name="form[selected_vintage_dates][]" multiple><option value="2026-12-15" selected>default</option></select>'
    fields+='<input name="form[entered_vintage_dates]">'
    fields+='<select name="form[file_type]"><option value="2">Observations by Vintage Date, All Observations</option></select>'
    fields+='<select name="form[file_format]"><option value="csv">Zipped CSV</option></select>'
    fields+='<button name="form[download_data]">Download</button>'
    return ('<form method="post" action="">'+fields+'</form>').encode()


def archive(header=None,readme=None,data_tail=b'\xffUNPARSED_AFTER_HEADER',extra=None,method=zipfile.ZIP_DEFLATED):
    header=header or 'DATE,VXVCLS_20140607,VXVCLS_20180103'
    readme=readme or 'VXVCLS\nVintage Dates:\n2014-06-07\n2018-01-03\n'
    out=BytesIO()
    with zipfile.ZipFile(out,'w',compression=method) as z:
        z.writestr('README.txt',readme);z.writestr('VXVCLS.csv',header.encode()+b'\n'+data_tail)
        for name,body in extra or []:z.writestr(name,body)
    return out.getvalue()


def reply(body,status=200,mime='application/zip',headers=None):
    return dict(body=body,status=status,headers=headers or {},record=dict(content_type=mime,slot=1))


class Fake:
    def __init__(self,replies):self.replies=list(replies);self.calls=[]
    def request(self,method,url,**kwargs):
        self.calls.append((method,url,kwargs));return self.replies.pop(0)


def run():
    C.form_contract(form())
    p=parse_qs(C.payload().decode(),keep_blank_values=True)
    assert p=={'form[units]':['lin'],'form[obs_start_date]':['2014-05-17'],'form[obs_end_date]':['2018-01-03'],
        'form[entered_vintage_dates]':['2014-06-07 2018-01-03'],'form[file_type]':['2'],
        'form[file_format]':['csv'],'form[download_data]':['']}
    for inject in ('<input name="form[units]">','<input type="hidden">','<input type="hidden" name="token" value="DUMMY">'):
        denied(lambda inject=inject:C.form_contract(form().replace(b'</form>',inject.encode()+b'</form>')))
    denied(lambda:C.form_contract(form().replace(b'All Observations',b'New and Revised Observations Only')))
    # Invalid UTF8/numeric tail MUST remain opaque during header-only phase.
    valid=archive();meta=C.zip_metadata(valid);assert meta['numeric_values_parsed'] is False
    for h in ('DATE,VXVCLS_20140607,VXVCLS_20261215','DATE,VXVCLS_20140607,VXVCLS_20140607',
              'DATE,VXVCLS_20140607,VIXCLS_20180103','DATE,VXVCLS_20140607,VXVCLS_20180103,EXTRA'):
        denied(lambda h=h:C.zip_metadata(archive(header=h)))
    denied(lambda:C.zip_metadata(archive(readme='VXVCLS\nVintage Dates:\n2014-06-07\n2026-12-15\n')))
    for name in ('../escape.txt','/escape.txt','C:/escape.txt','folder\\escape.txt'):
        denied(lambda name=name:C.zip_metadata(archive(extra=[(name,b'x')])))
    denied(lambda:C.zip_metadata(archive(extra=[(str(i)+'.txt',b'x') for i in range(7)])))
    denied(lambda:C.zip_metadata(archive(data_tail=b'x'*(C.UNZIP_LIMIT+1))))
    denied(lambda:C.zip_metadata(archive(method=zipfile.ZIP_BZIP2)))
    f=Fake([reply(form(),mime='text/html'),reply(valid)])
    assert workflow(f)['numeric_values_parsed'] is False and len(f.calls)==2
    f=Fake([reply(form(),mime='text/html'),reply(b'',302,headers={'Location':'/download/opaque?token=DUMMY'}),reply(valid)])
    workflow(f);assert len(f.calls)==3 and f.calls[-1][0]=='GET'
    for location in ('https://evil.invalid/file.zip',C.URL,C.URL+'#fragment','https://user:pass@alfred.stlouisfed.org/download'):
        f=Fake([reply(form(),mime='text/html'),reply(b'',302,headers={'Location':location})])
        denied(lambda:workflow(f));assert len(f.calls)==2
    f=Fake([reply(form(),mime='text/html'),reply(b'',302,headers={'Location':'/download/one'}),reply(b'',302,headers={'Location':'/download/two'})])
    denied(lambda:workflow(f));assert len(f.calls)==3
    f=Fake([reply(b'<html>captcha</html>',mime='text/html')]);denied(lambda:workflow(f));assert len(f.calls)==1
    return dict(passed=True,default_selection_cleared=True,UI_not_API_payload=True,
        unexpected_form_fields_denied=True,header_only_tail_opaque=True,extra_current_vintage_denied=True,
        unsafe_zip_denied=True,compressed_member_caps=True,max3_request_flow=True,
        no_external_or_repeated_redirect=True,HTTP_requests=0,numeric_values_parsed=False)
