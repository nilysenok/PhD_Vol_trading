"""Synthetic replay of preserved exact arithmetic against bounded sums."""
import importlib.util
import random
import sys
from fractions import Fraction as Q
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from aggregate import block
from kernel import METHODS, produce
from numeric import Expression as E, binary

HERE=Path(__file__).resolve().parent


def previous_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Replay(TestCase):
    def test_exact_and_directed_sums(self):
        previous=previous_module('r16_exact_previous',HERE/'numeric_initial.py')
        rng=random.Random(1616)
        terms=[Q(rng.randrange(-1000,1000),rng.randrange(1,10000)) for _ in range(100)]
        old=sum((previous.Expression(v) for v in terms),previous.Expression())
        new=sum((E(v) for v in terms),E())
        self.assertEqual(new.value,old.value)
        lo,hi=new.bounds(64)
        self.assertLessEqual(lo,old.value)
        self.assertGreaterEqual(hi,old.value)
        self.assertEqual(new.sign(),old.sign())
        self.assertEqual(new.number(),old.number())

    def test_aggregate_exact_replay(self):
        previous=previous_module('r16_exact_previous',HERE/'numeric_initial.py')
        with patch.dict(sys.modules,{'numeric':previous}):
            aggregate_old=previous_module('r16_aggregate_previous',HERE/'aggregate_initial.py')
        rng=random.Random(1617)
        rows=[]
        for name in ('A','B','C'):
            for j in range(4):
                e=tuple(2**rng.uniform(-4,4) for _ in range(3))
                means={r:2**rng.uniform(-4,4) for r in METHODS}
                p,_=produce(e,means)
                rows.append(dict(ticker=name,date=f'2015-01-{j+2:02}',
                            tp=f'2015-02-{j+2:02}',y=binary(2**rng.uniform(-4,4)),
                            weight=Q(1,12),mu=means,active=dict.fromkeys(METHODS,True),pred=p))
        left=aggregate_old.block(rows)
        right=block(rows)
        for old,new in zip(left[:2],right[:2]):
            self.assertEqual(set(old),set(new))
            for key in old:
                for field,value in old[key].items():
                    other=new[key][field]
                    if hasattr(value,'logs'):
                        self.assertEqual(value.value,other.value,(key,field))
                        self.assertEqual(value.logs,other.logs,(key,field))
                        self.assertEqual(value.sign(),other.sign(),(key,field))
                        self.assertEqual(value.number(),other.number(),(key,field))
                    else:
                        self.assertEqual(value,other,(key,field))
