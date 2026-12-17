"""Pure form/transport/ZIP fixtures; zero real requests, zero financial quotes."""
from hashlib import sha256
import io
from pathlib import Path
import tempfile
from urllib.parse import parse_qs
import zipfile
from . import contract as c
from .driver import workflow
from .transport import Transport, Stop


def form(extra='', label='Observations by Vintage Date, All Observations'):
    return ('''<form method="post" action=""><select name="form[units]"><option value="lin">Index</option></select>
<input name="form[obs_start_date]"><input name="form[obs_end_date]">
<select multiple name="form[selected_vintage_dates][]"><option selected value="2026-12-15">CURRENT</option></select>
<input name="form[entered_vintage_dates]"><select name="form[file_type]"><option value="2">'''+label+'''</option></select>
<select name="form[file_format]"><option value="csv">Zipped CSV</option></select>
<button name="form[download_data]">Download</button>'''+extra+'</form>').encode()


def archive(header='observation_date,VXVCLS_20140607,VXVCLS_20180103', name='VXVCLS.csv', extra=None):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt','VXVCLS\nVintage Dates:\n2014-06-07\n2018-01-03\n')
        z.writestr(name,header+'\n2014-05-19,ARTIFICIAL_UNREAD,ARTIFICIAL_UNREAD\n')
        if extra: z.writestr(*extra)
    return out.getvalue()


class Response:
    def __init__(self,status,body,mime='application/zip',location=None,fail=False):
        self.code=status;self.body=io.BytesIO(body);self.headers={'Content-Type':mime};self.fail=fail
        if location: self.headers['Location']=location
    def read(self,n):
        if self.fail:
            self.fail=False
            import http.client
            raise http.client.IncompleteRead(b'PARTIAL',100)
        return self.body.read(n)
    def close(self): pass
    def geturl(self): return self.url


class Opener:
    def __init__(self,responses): self.responses=list(responses);self.requests=[]
    def open(self,request,timeout):
        self.requests.append(request)
        assert timeout==30 and not request.has_header('Authorization') and not request.has_header('User-agent')
        response=self.responses.pop(0); response.url=request.full_url
        return response


def expect_stop(responses,count):
    with tempfile.TemporaryDirectory() as directory:
        opener=Opener(responses); transport=Transport(Path(directory),opener)
        try: workflow(transport)
        except (Stop,AssertionError,zipfile.BadZipFile): pass
        else: raise AssertionError('fixture must STOP')
        assert len(opener.requests)==count
        return transport


def main():
    assert c.TOTAL_LIMIT==1028387
    parsed=parse_qs(c.payload().decode(),keep_blank_values=True)
    assert parsed['form[file_type]']==['2'] and parsed['form[file_format]']==['csv']
    assert parsed['form[entered_vintage_dates]']==['2014-06-07 2018-01-03']
    assert 'form[selected_vintage_dates][]' not in parsed
    c.form_contract(form())
    for changed in (form('<input name="form[units]">'),form('<input type="hidden">'),form(label='New and Revised Observations Only'),form().replace(b'>Index</option>',b'>Levels</option>')):
        expect_stop([Response(200,changed,'text/html')],1)
    good=archive(); metadata=c.zip_metadata(good)
    assert metadata['numeric_values_parsed'] is False  # ARTIFICIAL_UNREAD proves no numeric parser
    with tempfile.TemporaryDirectory() as directory:
        opener=Opener([Response(200,form(),'text/html'),Response(302,b'',location='/download/artifact'),Response(200,good)])
        t=Transport(Path(directory),opener); out=workflow(t)
        assert len(t.log)==3 and out['vintage_order']==list(c.VINTAGES)
        assert t.total==sum(r['bytes'] for r in t.log) and t.total<=c.TOTAL_LIMIT
        assert opener.requests[2].get_method()=='GET' and opener.requests[2].data is None
    for location in ('https://other.invalid/file.zip','http://alfred.stlouisfed.org/file.zip',c.URL,
                     'https://user@alfred.stlouisfed.org/file.zip','/file.zip#fragment','/graph/save.php','/graph/publish','/graph/%73ave.php','/artifact?action=%73ave'):
        expect_stop([Response(200,form(),'text/html'),Response(302,b'',location=location)],2)
    expect_stop([Response(200,form(),'text/html'),Response(303,b'')],2)
    expect_stop([Response(200,form(),'text/html'),Response(200,b'<html>error</html>','text/html')],2)
    t=expect_stop([Response(200,form(),'text/html'),Response(200,b'partial',fail=True)],2)
    assert t.log[-1]['bytes']==7 and t.total==len(form())+7
    short=Response(200,form(),'text/html'); short.headers['Content-Length']=str(len(form())+10)
    expect_stop([short],1)
    expect_stop([Response(200,b'x'*(c.FORM_LIMIT+1),'text/html')],1)
    expect_stop([Response(200,form(),'text/html'),Response(200,b'x'*(c.ZIP_LIMIT+1))],2)
    for bad in (archive(header='observation_date,VXVCLS_20140607,VXVCLS_20261215'),
                archive(header='observation_date,VXVCLS'), archive(name='../VXVCLS.csv'),
                archive(extra=('huge.bin',b'x'*(c.UNZIP_LIMIT+1)))):
        try: c.zip_metadata(bad)
        except (AssertionError,zipfile.BadZipFile): pass
        else: raise AssertionError('unsafe/current/bomb ZIP must STOP')
    # CRC/member/path/compression checks are metadata-only.
    for kind in ('duplicate','symlink','bzip','many','canonical','crc'):
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z:
            z.writestr('README.txt','VXVCLS\nVintage Dates:\n2014-06-07\n2018-01-03\n')
            if kind=='symlink':
                info=zipfile.ZipInfo('link.csv'); info.external_attr=(0o120777<<16); z.writestr(info,'x')
            elif kind=='bzip':
                z.writestr('VXVCLS.csv','x',compress_type=zipfile.ZIP_BZIP2)
            elif kind=='many':
                for j in range(9): z.writestr(str(j)+'.txt','x')
            else:
                z.writestr('./VXVCLS.csv' if kind=='canonical' else 'VXVCLS.csv','PAYLOAD_FOR_CRC' if kind=='crc' else 'X')
                if kind=='duplicate':
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',UserWarning); z.writestr('VXVCLS.csv','X')
        broken=buf.getvalue()
        if kind=='crc':
            pos=broken.index(b'PAYLOAD_FOR_CRC'); broken=broken[:pos]+b'Q'+broken[pos+1:]
        try: c.zip_metadata(broken)
        except (AssertionError,zipfile.BadZipFile): pass
        else: raise AssertionError('unsafeZIP fixture must STOP')
    # Aggregate boundary cannot mistake read(0) for EOF on valid ZIP prefix.
    with tempfile.TemporaryDirectory() as directory:
        opener=Opener([Response(200,good+b'EXTRA')]); t=Transport(Path(directory),opener)
        t.total=c.TOTAL_LIMIT-len(good)
        try: t.request('GET',c.URL,artifact=True)
        except Stop: pass
        else: raise AssertionError('aggregate exhaustion must STOP before false EOF')
        assert t.total==c.TOTAL_LIMIT and t.log[0]['bytes']==len(good)
    # Header-only byte decode: invalid UTF8 in artificial data rows remains opaque.
    raw=io.BytesIO()
    with zipfile.ZipFile(raw,'w') as z:
        z.writestr('README.txt','VXVCLS\nVintage Dates:\n2014-06-07\n2018-01-03\n')
        z.writestr('VXVCLS.csv',b'observation_date,VXVCLS_20140607,VXVCLS_20180103\n\xff\xfe\n')
    assert c.zip_metadata(raw.getvalue())['numeric_values_parsed'] is False
    print('PASS: public form exactlabels/defaultclear/ZIPmetadata/no numeric/302only/sameorigin/partial/budgets; network0')


if __name__=='__main__': main()
