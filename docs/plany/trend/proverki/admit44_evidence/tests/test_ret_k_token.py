"""Isolated actual ret_k comparator, no strategy/module/data imports."""
import ast,os
from decimal import Decimal
from pathlib import Path
import pytest
SOURCE=Path(os.environ.get('AUDIT44_SAVED_SOURCE','/tmp/trend44_admit/saved44.py'))


def accepts(expected,stored):
    tree=ast.parse(SOURCE.read_text())
    helpers=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_calendar_token_equal']
    if helpers:
        env={};exec(compile(ast.Module(body=helpers,type_ignores=[]),str(SOURCE),'exec'),env)
        return env['_calendar_token_equal'](expected,stored)
    # Actual old shared comparator: error >=1e-8, including calendar contribution.
    audit=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='audit')
    test=next(n.test for n in ast.walk(audit) if isinstance(n,ast.If) and isinstance(n.test,ast.Compare)
              and isinstance(n.test.left,ast.Name) and n.test.left.id=='error')
    return not eval(compile(ast.Expression(test),str(SOURCE),'eval'),{'error':abs(expected-stored)})


@pytest.mark.parametrize('sign',[-1,1])
@pytest.mark.parametrize('quanta',[1,2])
def test_ret_k_wrong_quantized_token_is_rejected(sign,quanta):
    expected=18.19483441
    stored=float(Decimal('18.19483441')+sign*quanta*Decimal('0.00000001'))
    assert ('%.10g'%expected)!=('%.10g'%stored)
    assert not accepts(expected,stored),('wrong calendar token admitted',expected,stored,stored-expected)


@pytest.mark.parametrize('saved',[17.67118278,17.671182779999999])
def test_same_canonical_calendar_token_is_accepted(saved):
    assert accepts(17.67118278,saved)
