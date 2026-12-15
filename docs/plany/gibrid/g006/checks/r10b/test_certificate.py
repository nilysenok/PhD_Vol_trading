import json
import pytest
from certificate_io import decode,check_witness,integer


def example():
    frac=lambda n:dict(numerator=str(n),denominator='1')
    return dict(version=1,integer_encoding='decimal-string',bounds={k:[frac(0),frac(1)] for k in ['C_H','C_M','C_Z','V_missing','V_bit','U_bit']},witness=dict(cells=[dict(partition='H',key=['AFLT','1'],n='2',power='96',lo=['0','1'],hi=['2','3'],upper_code='0',possible_codes=['0','1'],exact_code=None)]))


def test_decode_and_witness():
    obj,bounds,cells=decode(json.dumps(example()),2);assert len(cells)==1
    check_witness(next(iter(cells.values())))
    x=example();x['witness']['cells'][0].update(lo=['0','0'],hi=['0','0'],possible_codes=['0','1'],exact_code='0')
    _,_,cells=decode(json.dumps(x),2);check_witness(next(iter(cells.values())))


def test_integer_and_duplicate_strictness():
    for x in [1,True,'+1','01','1.0','1e3']:
        with pytest.raises(ValueError):integer(x)
    x=example();x['witness']['cells'][0]['exact_code']='0'
    _,_,cells=decode(json.dumps(x),2)
    with pytest.raises(ValueError):check_witness(next(iter(cells.values())))
    x=example();x['witness']['cells']*=2
    with pytest.raises(ValueError):decode(json.dumps(x),2)
    with pytest.raises(ValueError):decode('{"version":1,"version":1}',2)
    x=example();x['witness']['cells'][0]['power']=96
    with pytest.raises(ValueError):decode(json.dumps(x),2)


def test_data_reader_gate():
    from inputs import read_inputs
    with pytest.raises(AssertionError):read_inputs()


def test_cell_containment_not_overlap():
    from compare import containment,require_encloses
    from aggregate import Bounds
    from fractions import Fraction
    x=example();_,_,cells=decode(json.dumps(x),2);outer=next(iter(cells.values()))
    x=example();x['witness']['cells'][0].update(power='97',lo=['0','2'],hi=['4','6'])
    _,_,cells=decode(json.dumps(x),2);inner=next(iter(cells.values()))
    good,bad,unresolved=containment(outer,inner);assert good.all() and not bad.any() and not unresolved.any()
    with pytest.raises(ValueError):require_encloses(Bounds(Fraction(1),Fraction(2)),Bounds(Fraction(0),Fraction(2)),'demo')
