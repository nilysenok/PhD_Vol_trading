from fractions import Fraction
from hashlib import sha256
import pytest

from peer606.invariants import Compare
from peer606.packet import Seal, common_effects, decode, ratio, sensitivity


def fixture():
    body = b'key,number\n"a,a",0\nb,\n'
    data = {str(i): body for i in range(39)}
    seals = {key: Seal(sha256(body).hexdigest(), 2, ('key', 'number'), len(body)) for key in data}
    return data, seals


def test_sealed():
    data, seals = fixture()
    out = decode(data, seals)
    assert len(out) == 39
    assert out['1'] == [{'key': 'a,a', 'number': '0'}, {'key': 'b', 'number': ''}]


def test_validate_all_before_decoding():
    data, seals = fixture()
    data['0'] = b'\xff'
    seals['0'] = Seal(sha256(data['0']).hexdigest(), 0, ('key', 'number'))
    data['38'] = data['38'].replace(b'0', b'1')
    with pytest.raises(ValueError, match='digest'):
        decode(data, seals)


@pytest.mark.parametrize('bad', ['name', 'extra', 'count', 'width', 'missing', 'columns',
                                 'duplicate', 'length', 'null', 'rows', 'line'])
def test_bad_packet(bad):
    data, seals = fixture()
    old = seals['1']
    if bad == 'name':
        data['replacement'] = data.pop('1')
    elif bad == 'extra':
        data['extra'] = data['1']
    elif bad == 'count':
        del seals['1']
    elif bad == 'missing':
        del data['1']
    elif bad == 'length':
        seals['1'] = Seal(old.digest, old.rows, old.columns, old.size - 1)
    elif bad == 'rows':
        seals['1'] = Seal(old.digest, old.rows + 1, old.columns)
    else:
        raw = {'width': b'key,number\na,1,1\nb,1\n',
               'columns': b'number,key\n1,a\n1,b\n',
               'duplicate': b'key,key\na,1\nb,2\n',
               'line': b'key,number\n\nb,2\n',
               'null': b'key,number\na,1\nb,\x00\n'}[bad]
        data['1'] = raw
        seals['1'] = Seal(sha256(raw).hexdigest(), 2, old.columns)
    with pytest.raises(ValueError):
        decode(data, seals)


@pytest.mark.parametrize('n,d', [('1.0','2'), ('+1','1'), ('','1'), ('1',''), ('0','0'),
                                 ('0','-1'), ('nan','1'), (0,1), ('1','2.0')])
def test_bad_integer_strings(n, d):
    with pytest.raises(ValueError):
        ratio(n, d)


def test_close_means_and_exact_d():
    check = Compare()
    z = str(2**300)
    # The published difference can be smaller than one ULP of either mean.
    rows = [('1', z, 1, 2.**-300, 30., 30.), ('-1', z, -1, -2.**-300, 30., 30.),
            ('0','1',0,0.,30.,30.)]
    d = sensitivity(5, rows, False, check, 'example')
    assert d.values == (Fraction(1,2**300), Fraction(-1,2**300), 0)
    assert d.signs == (1,-1,0) and check.count == 6
    for bad in [('1',z,0,0.,30.,30.), ('1',z,1,0.,30.,31.), ('1',z,1,1.,30.,30.)]:
        with pytest.raises(ValueError):
            sensitivity(5, [bad, *rows[1:]], False, check, 'mutation')


def test_empty():
    check = Compare()
    row = ('', '', None, None, None, None)
    assert sensitivity(0, [row] * 3, None, check, 'empty').mass == 0
    for wrong in [(0,None,None,None), (None,0.,None,None), (None,None,0.,0.)]:
        with pytest.raises(ValueError):
            sensitivity(0, [('', '', *wrong), row, row], None, check, 'wrong')


def test_two_shifts():
    assert common_effects((1, 2), (5, 1), (2, 1), Compare(), 'sample') == (5, -3)
