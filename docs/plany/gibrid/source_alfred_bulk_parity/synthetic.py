"""Pure ZIP/CSV fixtures only; no actual quote-value bodies or network reads."""
from hashlib import sha256
from decimal import Decimal
from dataclasses import replace
import io,zipfile,json,socket,tempfile
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from .metadata import Schema,ParityStop,inspect
from .parity import compare
HERE=Path(__file__).resolve().parent
SCHEMA=Schema('VIXCLS',('2014-06-07','2018-01-03'),'2014-05-17','2018-01-03','README.txt','data.csv')
README='''Series ID: VIXCLS
Output Format: Observations by Vintage Date, All Observations
File Created: 2026-12-16 6:53 PM CST
Units
Index 2014-04-17 Current
Frequency
Daily, Close 2010-11-22 Current
Vintage Dates Specified:
----------
2014-06-07
2018-01-03
----------
'''
HEADER='observation_date,VIXCLS_20140607,VIXCLS_20180103\n'
BULK=HEADER+'2014-06-06,11.000,20\n2018-01-03,.,12\n'

def archive(data=BULK,readme=README,extra=None):
    out=io.BytesIO()
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.txt',readme);z.writestr('data.csv',data)
        if extra:z.writestr(*extra)
    return out.getvalue()

def refs(first='2014-06-06,11\n',second='2018-01-03,12.00\n'):
    bodies={'old1.csv':('observation_date,VIXCLS_20140607\n'+first).encode(),
            'old2.csv':('observation_date,VIXCLS_20180103\n'+second).encode()}
    bindings=[dict(series='VIXCLS',vintage=v,observation_start=s,observation_end=v,
        body=k,body_sha256=sha256(bodies[k]).hexdigest()) for k,v,s in [
        ('old1.csv','2014-06-07','2014-05-17'),('old2.csv','2018-01-03','2017-12-13')]]
    return bindings,bodies

def main():
    sockets=[];old=socket.socket.connect
    def no_socket(self,address):sockets.append(str(address));raise AssertionError('no HTTP/network in parity preparation')
    socket.socket.connect=no_socket
    counter=[]
    def spy(x):counter.append(x);return Decimal(x)
    def stop(blob,bindings=None,bodies=None,pre_numeric=True,schema=SCHEMA):
        a,b=refs();counter.clear()
        try:compare(blob,schema,bindings if bindings is not None else a,bodies if bodies is not None else b,number=spy)
        except ParityStop:pass
        else:raise AssertionError('mutation admitted')
        if pre_numeric:assert not counter,'Decimal ran before required structural/future/grid gates'
    try:
        a,b=refs();good=compare(archive(),SCHEMA,a,b)
        assert good['passed'] and sum(x['rows'] for x in good['reference_windows'])==2
        # All future cells checked before ANY Decimal, even first column's later rows.
        stop(archive(BULK.replace('2018-01-03,.,12','2018-01-03,SECRET_NOT_A_NUMBER,12')))
        stop(archive(BULK.replace('2018-01-03,.,12','2018-01-03,0,12')))
        stop(archive(BULK.replace('2014-06-06,11.000','2014-06-06,11.000').replace('2018-01-03,.,12','2018-01-04,.,12')))
        stop(archive(BULK.replace('VIXCLS_20140607','VIXCLS_20261216')))
        stop(archive(readme=README.replace('Vintage Dates Specified:','File Created:')))
        stop(archive(readme=README.replace('Series ID: VIXCLS','Series ID: WRONG')))
        stop(archive(readme=README.replace('All Observations','New and Revised Observations Only')))
        stop(archive(readme=README.replace('2018-01-03\n----','2026-12-16\n----')))
        stop(archive(extra=('../escape.txt','bad')))
        stop(b'<html>not zip</html>')
        stop(archive(),schema=replace(SCHEMA,max_uncompressed=1))
        # Full old-window grid, not a favorable intersection; NA is a present row.
        a,b=refs(first='2014-06-05,.\n2014-06-06,11\n');stop(archive(),a,b)
        stop(archive(BULK.replace('2014-06-06,11.000,20','2014-06-05,.,20\n2014-06-06,11.000,20')))
        a,b=refs();a[0]['body_sha256']='bad';stop(archive(),a,b)
        a,b=refs();a[0]['observation_start']='2014-06-06';stop(archive(),a,b)
        # Decimal exact equality (not epsilon); zero is not provider-missing.
        stop(archive(BULK.replace('11.000','11.00000000000000000001')),pre_numeric=False)
        a,b=refs(first='2014-06-06,.\n');stop(archive(),a,b,pre_numeric=False)
        a,b=refs(first='2014-06-06,0\n');stop(archive(BULK.replace('11.000','.')),a,b,pre_numeric=False)
        a,b=refs(first='2014-06-06,.\n');na=compare(archive(BULK.replace('11.000','.')),SCHEMA,a,b)
        assert na['reference_windows'][0]['na']==1
        # Bytes outside both old windows are not converted to numbers.
        outside=BULK.replace('2018-01-03,.,12','2015-01-05,.,UNPARSED_TOKEN\n2018-01-03,.,12')
        a,b=refs();assert compare(archive(outside),SCHEMA,a,b)['passed']
        stop(archive(readme=README+'Series ID: VIXCLS\n'))
        stop(archive(readme=README+'Output Format: Observations by Vintage Date, All Observations\n'))
        from . import admission as A
        from .runner import run
        reads=[]
        def forbidden(self):reads.append(str(self));raise AssertionError('observation body opened without grant')
        with patch.object(Path,'read_bytes',forbidden):
            try:run(None)
            except ParityStop:pass
            else:raise AssertionError('missing grant admitted')
        assert not reads
        # Independent fake git responses: absence, drift, nonancestor are denied.
        with tempfile.TemporaryDirectory() as td:
            repo=Path(td);sealed=repo/'sealed.py';sealed.write_bytes(b'code')
            def git_ok(args,**kw):
                return SimpleNamespace(returncode=0,stdout=b'code' if args[1]=='show' else b'')
            with patch.object(A,'REPO',repo),patch.object(A,'sealed_paths',lambda:[sealed]):
                with patch.object(A.subprocess,'run',git_ok):A.committed('a'*40)
                for bad in (SimpleNamespace(returncode=1,stdout=b''),SimpleNamespace(returncode=0,stdout=b'drift')):
                    with patch.object(A.subprocess,'run',lambda *args,**kw:bad):
                        try:A.committed('a'*40)
                        except ParityStop:pass
                        else:raise AssertionError('git binding drift admitted')
        assert not sockets
        report=dict(passed=True,synthetic_only=True,actual_numeric_reads=0,network_calls=0,
            future_before_decimal=True,missing_row_not_na=True,full_reference_windows=True,
            no_tolerances=True,no_fill=True,source_model_admission=False,predictor_admission=False,
            code_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(HERE.glob('*.py'))})
    finally:socket.socket.connect=old
    (HERE/'SYNTHETIC_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PASS: independent ZIP/header/README/future-NA/full-window exact parity fixtures; actual quote reads0')

if __name__=='__main__':main()
