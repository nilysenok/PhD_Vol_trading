"""Synthetic integration and stage barriers; no historical table access."""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
from aggregate import block
from kernel import METHODS, MENUS, produce
from numeric import binary, Expression as E
from reporting import assess, compare_old
from storage import HERE, bounds, check_key, read_old, load_rows, dump_rows
from test_synthetic import example_rows


class Extended(TestCase):
    def test_name_within_requires_rational_part(self):
        rows=[]
        for i in ('A','B'):
            pred={menu:dict.fromkeys(METHODS,1.) for menu in MENUS}
            for menu in MENUS:
                pred[menu]['L']=2. if i=='A' else 1.
            rows.append(dict(ticker=i,date='2015-01-02',tp='2015-02-02',
                         y=Q(1),weight=Q(1,2),mu=dict.fromkeys(METHODS,1.),
                         active=dict.fromkeys(METHODS,True),pred=pred))
        _,_,_,names=block(rows)
        first=names['M1','W']['A']['within']-names['M1','L']['A']['within']
        second=names['M1','W']['B']['within']-names['M1','L']['B']['within']
        expected_a=E.terms(Q(1,6),[(Q(2,3),Q(1,2))])
        expected_b=E.terms(-Q(1,6),[(Q(4,3),Q(1,2))])
        self.assertEqual((first-expected_a).sign(),0)
        self.assertEqual((second-expected_b).sign(),0)
        self.assertEqual((first-E(0,{Q(2,3):Q(1,2)})).value,Q(1,6))

    def test_common_scale_within_zero(self):
        rows=example_rows()
        for row in rows:
            for menu in MENUS:
                row['pred'][menu]['L']=2*row['pred'][menu]['W']
        _,cc,_,_=block(rows)
        for menu in MENUS:
            self.assertEqual(cc[menu,'L']['within'].sign(),0)

    def test_history_stage_barriers(self):
        for name,stage in [('labels',0),('R15A_EARLY_LEDGER',0),
                            ('R15A_EARLY_LEDGER',1),('features',2),('../labels',2)]:
            with self.assertRaises(PermissionError):
                list(read_old(name,stage))

    def test_future_and_unapproved_key(self):
        for key in [('E2019','2019','22','A','2019-01-02'),
                     ('E2016','2016','22','A','2017-01-01'),
                     ('E2018','2018','5','A','2018-01-02')]:
            with self.assertRaises(ValueError):
                check_key(key)
        check_key(('E2016','2015Q1','22','A','2015-03-31'))

    def test_comparison_requires_own_freeze(self):
        with TemporaryDirectory(prefix='synthetic_',dir=HERE) as temp:
            with self.assertRaises(PermissionError):
                compare_old(Path(temp),{}, {})

    def test_exact_frozen_roundtrip_no_overwrite(self):
        with TemporaryDirectory(prefix='synthetic_',dir=HERE) as temp:
            dest=Path(temp)/'synthetic.jsonl.gz'
            rows=[dict(x=0.1,y=2**-1022,z=[1.,2.,3.])]
            dump_rows(dest,rows)
            self.assertEqual(list(load_rows(dest)),rows)
            with self.assertRaises(FileExistsError):
                dump_rows(dest,rows)

    def test_full_artificial_18_blocks(self):
        groups={}
        coverage=Counter()
        blocks=[(b,str(y)+f'Q{q}') for b,stop in [('E2016',2016),('E2018',2018)]
                for y in range(2015,stop) for q in range(1,5)]
        blocks += [('E2016','2016'),('E2018','2018')]
        for branch,blockid in blocks:
            start,_=bounds(branch,blockid)
            rows=[]
            for i in range(17):
                for j in range(2):
                    y=float(1+(i%3)+j)
                    means=dict(W=y+1,L=y,R=y+.25,A=y+.5,H=y+.75)
                    forecasts,_=produce((y/2,y,y*2),means)
                    day=start.replace(day=2+j).isoformat()
                    tp=start.replace(day=24+j).isoformat()
                    rows.append(dict(ticker=f'S{i:02}',date=day,tp=tp,y=binary(y),
                                     weight=Q(1,34),mu=means,
                                     active=dict.fromkeys(METHODS,True),pred=forecasts))
            groups[branch,blockid]=rows
            coverage[branch,blockid,'ok']=len(rows)
        with TemporaryDirectory(prefix='synthetic_',dir=HERE) as temp:
            out=Path(temp)
            with patch('reporting.join_labels',return_value=(groups,coverage)), \
                    patch('reporting.read_old',side_effect=AssertionError('unexpected historical read')):
                losses,refs=assess(out)
            ledger=list(load_rows(out/'ledger.jsonl.gz'))
            self.assertEqual(len(ledger),1182)
            self.assertEqual(sum(r['attempts'] for r in ledger),270)
            self.assertEqual(Counter(r['kind'] for r in ledger),
                             Counter(loss=270,contrast=216,name=408,transfer=216,reference=72))
            self.assertEqual(len(losses),90)
            self.assertEqual(len(refs),72)
            self.assertEqual(len(list(load_rows(out/'decision.jsonl.gz'))),72)
            self.assertEqual(len(list(load_rows(out/'verdict.jsonl.gz'))),12)
            self.assertTrue(all(r['full_openings']==r['test2019_openings']==0 for r in ledger))
