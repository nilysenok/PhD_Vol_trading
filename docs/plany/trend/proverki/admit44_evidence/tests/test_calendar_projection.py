"""Known saved scalars; isolated expected expression, no imports/model/data IO."""
import ast,os
from pathlib import Path
import pytest
SOURCE=Path(os.environ.get('AUDIT44_METRIC_SOURCE','/tmp/trend44_admit/own44_metrics.py'))
CASES=[(17.667058823529413,1.000233426704015,17.67118278,17.67118280),
       (19.243529411764705,1.000233426704015,19.24802136,19.24802138)]


def projection(ret252,factor):
    tree=ast.parse(SOURCE.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='metrics')
    result=next(n.value for n in fn.body if isinstance(n,ast.Return))
    expr=next(v for k,v in zip(result.keys,result.values) if isinstance(k,ast.Constant) and k.value=='calendar_income_legacy')
    return eval(compile(ast.Expression(expr),str(SOURCE),'eval'),{'ret252':ret252,'factor':factor,'key':'full'})


@pytest.mark.parametrize('ret252,factor,saved,wrong',CASES)
def test_known_registry_two_stage_serialization(ret252,factor,saved,wrong):
    assert float('%.10g'%(float('%.10g'%ret252)*factor))==saved
    assert projection(ret252,factor)==saved


@pytest.mark.parametrize('ret252,factor,saved,wrong',CASES)
def test_wrong_stored_digit_is_rejected_by_unchanged_threshold(ret252,factor,saved,wrong):
    # Existing audit rejects max error >=1e-8; do NOT widen it.
    assert abs(projection(ret252,factor)-wrong)>=1e-8
