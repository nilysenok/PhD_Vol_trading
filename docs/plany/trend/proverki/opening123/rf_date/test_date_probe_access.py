"""Prepared synthetic access fixtures; NO execution before explicit root GO."""
import datetime as dt
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace
import pytest
SOURCE=Path(os.environ.get('RF_PROBE_SOURCE','/tmp/trend_rf_boundary_review/date_probe.py'))
HEADER=b'date,trading_ret,total_ret,excess_ret\n'


@pytest.fixture
def probe():
    spec=importlib.util.spec_from_file_location('isolated_date_probe',SOURCE)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


class PoisonAccess(AssertionError):pass


class PoisonMM:
    """Byte access model: future payload inaccessible, numeric slices forbidden."""
    def __init__(self,data,forbidden=(),numeric=()):
        self.data=data;self.forbidden=list(forbidden);self.numeric=list(numeric);self.trace=[]
    def byte(self,i):
        if any(a<=i<z for a,z in self.forbidden):raise PoisonAccess('future numeric byte addressed')
        return self.data[i]
    def __getitem__(self,key):
        if not isinstance(key,slice):return self.byte(key)
        a,z,step=key.indices(len(self.data))
        if any(a<d and z>c for c,d in self.numeric):raise PoisonAccess('numeric payload materialized')
        self.trace.append(('slice',a,z))
        return bytes(self.byte(i) for i in range(a,z,step))
    def find(self,needle,a=0,z=None):
        z=len(self.data) if z is None else min(z,len(self.data))
        assert len(needle)==1,'fixture only expects single-byte C-find operations'
        self.trace.append(('find',needle,a,z))
        for i in range(a,z):
            if self.byte(i)==needle[0]:return i
        return -1
    def __enter__(self):return self
    def __exit__(self,*args):return False


@pytest.mark.parametrize('accepted',[False,True])
def test_future_STOP_before_any_numeric_access(probe,accepted):
    past=b'2026-02-03,0.01,0.02,0.03\n' if accepted else b''
    row=b'2026-03-02,POISON_FUTURE_999999\n'
    data=HEADER+past+row;start=len(HEADER)+len(past)+11
    numeric=[]
    if accepted:numeric.append((len(HEADER)+11,len(HEADER)+len(past)-1))
    mm=PoisonMM(data,[(start,len(data))],numeric)
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(data))
    assert caught.value.details['status']=='STOP_FUTURE_DATE'
    assert caught.value.details['first_future_date']=='2026-03-02'
    assert caught.value.details['accepted_rows']==int(accepted)
    assert 'POISON' not in repr(caught.value.details)


def test_missing_header_future_firstrow_never_becomes_header_payload(probe):
    data=b'2026-03-02,POISON_FUTURE_999999\n';mm=PoisonMM(data,[(11,len(data))])
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(data))
    assert caught.value.details['status']=='UNKNOWN'


@pytest.mark.parametrize('token',[b'2026-02-30',b'2026-2-03',b'"2026-03-02"',b'NaT',b'no-date'])
def test_bad_date_refuses_before_body(probe,token):
    data=HEADER+token+b',POISON_BAD_BODY\n';body=len(HEADER)+len(token)+1
    mm=PoisonMM(data,[(body,len(data))])
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(data))
    assert caught.value.details['status']=='UNKNOWN'


@pytest.mark.parametrize('date',[b'2026-02-03',b'2026-02-02'])
def test_duplicate_or_reverse_order_refuses_before_second_body(probe,date):
    first=b'2026-02-03,0,0,0\n';data=HEADER+first+date+b',POISON_ORDER\n'
    mm=PoisonMM(data,[(len(HEADER)+len(first)+11,len(data))])
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(data))
    assert caught.value.details['status']=='UNKNOWN'
    assert 'increasing' in caught.value.details['reason']


@pytest.mark.parametrize('header',[b'cash,date\n',b'"date",trading_ret,total_ret,excess_ret\n',b'unknown\n'])
def test_unknown_or_not_datefirst_header_refuses(probe,header):
    data=header+b'2026-03-02,POISON_HEADER\n'
    mm=PoisonMM(data,[(len(header)+11,len(data))])
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(data))
    assert caught.value.details['status']=='UNKNOWN'


@pytest.mark.parametrize('header',[HEADER,b',trading_ret,total_ret,excess_ret\n',
                                  b'date,trading_ret,total_ret,excess_ret,exposure\r\n'])
def test_accepted_headers_dates_only_no_numeric_slice(probe,header):
    body=b'2025-12-30,SECRET_1,SECRET_2,SECRET_3\n';data=header+body
    mm=PoisonMM(data,numeric=[(len(header)+11,len(data)-1)])
    got=probe.scan_dates(mm,len(data))
    assert got['status']=='BOUNDED' and got['rows']==1
    assert got['first_date']==got['last_date']=='2025-12-30'
    assert 'SECRET' not in repr(got)


@pytest.mark.parametrize('body',[b'2025-12-30,"0\n1",0,0\n',b'2025-12-30,0,0,0'])
def test_quoted_or_unterminated_accepted_record_refuses(probe,body):
    mm=PoisonMM(HEADER+body)
    with pytest.raises(probe.StopProbe) as caught:probe.scan_dates(mm,len(mm.data))
    assert caught.value.details['status']=='UNKNOWN'


@pytest.mark.parametrize('drift',['before','fd','during'])
def test_stat_drift_refuses_without_actual_file_IO(probe,monkeypatch,drift):
    data=HEADER+b'2025-12-30,0,0,0\n';calls={'path':0,'fd':0,'open':0,'map':0}
    def stat(changed=False):return SimpleNamespace(st_size=len(data),st_mtime_ns=2 if changed else 1,st_ctime_ns=1,st_ino=1,st_dev=1)
    class Handle:
        def __enter__(self):return self
        def __exit__(self,*a):return False
        def fileno(self):return 42
    class FakePath:
        def stat(self):
            calls['path']+=1
            return stat(drift=='before' or (drift=='during' and calls['path']>1))
        def open(self,*a,**kw):calls['open']+=1;return Handle()
        def __str__(self):return '/tmp/synthetic.csv'
    def fd(*a):calls['fd']+=1;return stat(drift=='fd')
    def mapping(*a,**kw):
        calls['map']+=1;assert kw['access']==probe.mmap.ACCESS_READ
        return PoisonMM(data,numeric=[(len(HEADER)+11,len(data)-1)])
    monkeypatch.setattr(probe,'Path',lambda path:FakePath())
    monkeypatch.setattr(probe,'os',SimpleNamespace(fstat=fd))
    monkeypatch.setattr(probe,'mmap',SimpleNamespace(mmap=mapping,ACCESS_READ=probe.mmap.ACCESS_READ))
    with pytest.raises(probe.StopProbe) as caught:probe.probe_file('ignored',probe.stable(stat()))
    assert caught.value.details['status']=='UNKNOWN'
    if drift=='before':assert calls['open']==calls['map']==0
    if drift=='fd':assert calls['map']==0


def test_output_TMP_alias_resolves_on_both_sides_before_inventory(probe,monkeypatch):
    class ReachedInventory(Exception):pass
    RealPath=Path
    class MacPath(type(Path())):
        def resolve(self,*a,**kw):
            text=str(self)
            return RealPath('/private/tmp'+text[4:]) if text=='/tmp' or text.startswith('/tmp/') else RealPath(text)
    def inventory():raise ReachedInventory('output accepted, no file reads')
    monkeypatch.setattr(probe,'Path',MacPath);monkeypatch.setattr(probe,'inventory',inventory)
    monkeypatch.setattr('sys.argv',['probe','--go','--output','/tmp/rf_fake_probe_exclusive_no_file.json'])
    with pytest.raises(ReachedInventory):probe.main()
