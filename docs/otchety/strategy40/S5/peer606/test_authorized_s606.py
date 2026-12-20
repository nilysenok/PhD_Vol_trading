from io import StringIO
import csv
import pytest
from peer606.authorized import Bindings, chain, inspect_data, verified
from peer606.matrix import digest
from peer606.record import packed
from peer606.test_public_peer_s606 import filled, counter
from peer606.universe import TABLES


def fake_receipt():
    a=dict(event='START',calls=0,pins={'p':'0'})
    b=dict(event='SUCCESS',calls=0,result=dict(rows=69048,checks=82952,max_error=1e-14,
           boundaries={'fractional':298},files={k:'e'*64 for k in TABLES}))
    return packed(a)+packed(b)


def fixture(full=False):
    data,files,columns={},{},{}
    inputs=filled() if full else {k:[{'x':'zero'}] for k in TABLES}
    for k,rows in inputs.items():
        head=tuple(rows[0] if rows else TABLES[k].split())
        buf=StringIO(newline='')
        out=csv.DictWriter(buf,fieldnames=head)
        out.writeheader()
        out.writerows(rows)
        data[k]=buf.getvalue().encode()
        files[k]=dict(bytes=len(data[k]),rows=len(rows),sha=digest(data[k]))
        columns[k]=head
    return data,files,sum(f['rows'] for f in files.values()),columns


def test_binding():
    b=Bindings('d'*9,'e'*64,50000)
    with pytest.raises(ValueError):
        Bindings('e'*9,b.receipt,b.lines,count='a'*64)
    with pytest.raises(ValueError):
        Bindings('ab/../../',b.receipt,40000)
    journal=fake_receipt()
    chain(journal,{'p':'0'},digest(journal))
    with pytest.raises(ValueError):
        chain(journal,{},digest(journal))
    with pytest.raises(ValueError):
        chain(journal,{'p':'0'},'a'*64)


@pytest.mark.parametrize('bad',['rows','length','size','name','digest','total','header','swapped'])
def test_tampering(bad):
    data,files,n,headers=fixture()
    if bad=='rows':
        files['scores']['rows']=0
        files['days']['rows']=2
    if bad=='length':
        files['C']['bytes']+=1
    if bad=='size':
        files.pop('V')
    if bad=='name':
        files['../V']=files.pop('V')
    if bad=='digest':
        data['S']+=b' '
    if bad=='total':
        n+=1
    if bad=='header':
        headers['quantiles']=('y',)
    if bad=='swapped':
        data['scores']=b'\xff'
        files['scores']['sha']=digest(data['scores'])
        files['scores']['bytes']=1
        data['strata']+=b' '
    with pytest.raises(ValueError) as err:
        verified(data,files,n,headers)
    assert not isinstance(err.value,UnicodeDecodeError)


def test_all_counts():
    d=inspect_data(*fixture(True),counter())
    assert d['N']==21030 and d['comparisons']['all']==24
    # Extra 77 year-months, 11 months and 21 quarters per book, 17 names per
    # quarter. Three balance checks on each, twelve additional quarterly totals.
    extra=25*(3*(77+11+21+21*17)+12*21)
    assert len(d['files'])==39 and d['checks']==49121+extra
    assert len(d['pairs'])==86 and d['tables']['ticker_quarter']==25*17*28
