"""Integrity checks for the evidence index. All cases use temporary inputs."""
import csv
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prepare_refs import export

# S6/preflight has its own check.py, which may already be imported by pytest.
spec = importlib.util.spec_from_file_location('strategy40_registry', Path(__file__).with_name('check.py'))
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def write(file, header, rows):
    with file.open('w') as f:
        print(header, file=f)
        csv.writer(f).writerows(rows)


class Registry(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.d = self.root/'S2'
        self.d.mkdir()
        (self.d/'ANALYSIS.md').write_text('S2 https://example.com/ source.md')
        self.p = self.d/'PLAN.csv'
        self.rows = [[i, f'q{i}', f'a{i}', f'b{i}', f'c{i}', 'base', 'threshold', 'link'] for i in range(1,41)]
        write(self.p, check.PLAN, self.rows)
        self.r = self.d/'RESULTS.csv'
        self.goals = self.root/'GOALS.csv'

    def test_exact_plan(self):
        check.plan(self.d)
        self.rows[1][2] = '  A1  '
        write(self.p, check.PLAN, self.rows)
        with self.assertRaises(ValueError):
            check.plan(self.d)
        write(self.p, check.PLAN, self.rows[:-1])
        with self.assertRaises(ValueError):
            check.plan(self.d)

    def test_results_required(self):
        self.assertEqual(check.status(self.d), 0)
        with self.assertRaises(ValueError):
            check.rounds(self.d)
        rows = []
        for i in range(1,41):
            row = [i, check.sha(self.p), 'REJECT']
            for field in ('report','verification'):
                filename = self.d / f'{field}{i}'
                filename.write_text(f'{i} {field}')
                row.extend([filename.name, check.sha(filename)])
            rows.append(row)
        write(self.r, check.RESULT, rows)
        check.rounds(self.d)
        with self.assertRaises(FileNotFoundError):
            check.review(self.d)
        (self.d/'REVIEW.md').write_text('ANALYSIS.md '+check.sha(self.r))
        check.review(self.d)
        for field, value in [(0,2),(1,'0'*64),(2,'ERROR'),(3,'../GOALS.csv'),(6,'0'*64)]:
            old = rows[0][field]
            rows[0][field] = value
            write(self.r, check.RESULT, rows)
            with self.assertRaises(ValueError):
                check.status(self.d)
            rows[0][field] = old
        rows[1][-2:] = rows[0][-2:]
        write(self.r, check.RESULT, rows)
        with self.assertRaises(ValueError):
            check.status(self.d)

    def test_following_series(self):
        later = self.d/'series02'
        later.mkdir()
        with self.assertRaisesRegex(ValueError,'0/40'):
            check.series(self.d,check.status)
        old = []
        for i in range(1,41):
            entry = [i,check.sha(self.p),'REJECT']
            for kind in ('report','verification'):
                path = self.d/f'{kind}{i}'
                path.write_text(str(path))
                entry.extend([path.name,check.sha(path)])
            old.append(entry)
        write(self.r,check.RESULT,old)
        with self.assertRaises(FileNotFoundError):
            check.series(self.d,check.status)
        (self.d/'REVIEW.md').write_text('ANALYSIS.md '+check.sha(self.r))
        (later/'ANALYSIS.md').write_text('S2 https://example.com/ unknown.md')
        with self.assertRaisesRegex(ValueError,'предыдущей серии'):
            check.series(self.d,check.status)
        (later/'ANALYSIS.md').write_text('S2 https://example.com/ ../REVIEW.md')
        self.assertEqual(check.series(self.d,check.status),0)
        self.assertEqual(check.summary(self.d),40)
        for stage in (check.plan,check.rounds,check.review):
            with self.assertRaises(FileNotFoundError):
                check.series(self.d,stage)
        write(later/'RESULTS.csv',check.RESULT,[])
        with self.assertRaises(FileNotFoundError):
            check.series(self.d,check.status)
        (later/'PLAN.csv').write_text(self.p.read_text().replace('q1','new1'))
        self.assertEqual(check.series(self.d,check.status),0)
        row = [1,check.sha(later/'PLAN.csv'),'REJECT']
        for kind in ('report','verification'):
            path = later/kind
            path.write_text((self.d/(kind+'1')).read_text())
            row.extend([kind,check.sha(path)])
        write(later/'RESULTS.csv',check.RESULT,[row])
        with self.assertRaisesRegex(ValueError,'повтор свидетельства'):
            check.series(self.d,check.status)
        with self.assertRaisesRegex(ValueError,'повтор свидетельства'):
            check.summary(self.d)
        for i in [3,5]:
            path = later/row[i]
            path.write_text('new '+path.name)
            row[i+1] = check.sha(path)
        write(later/'RESULTS.csv',check.RESULT,[row])
        self.assertEqual(check.series(self.d,check.status),1)
        self.assertEqual(check.summary(self.d),41)
        (self.d/'REVIEW.md').write_text('ANALYSIS.md')
        with self.assertRaisesRegex(ValueError,'реестру'):
            check.summary(self.d)
        (self.d/'REVIEW.md').write_text('ANALYSIS.md '+check.sha(self.r))
        (self.d/'series04').mkdir()
        with self.assertRaisesRegex(ValueError,'series03'):
            check.series(self.d,check.plan)

    def test_no_evaluation_from_development_only(self):
        with self.assertRaisesRegex(ValueError,'нет GOALS.csv'):
            check.goals(self.root)

    def test_nested_windows(self):
        rows = []
        for s, vals in check.TARGETS.items():
            for i, w in enumerate(check.WINDOWS):
                proof = self.root / f'proof{s}{i}'
                proof.write_text(s+w)
                rows.append([s, check.FROZEN.get(s, 'v1'), w, *vals, proof.name, check.sha(proof)])
        write(self.goals, check.GOAL, rows)
        check.goals(self.root)
        for i, j, val in [(0,1,'v2'), (3,1,'v2'), (1,2,check.WINDOWS[0]), (2,3,'NaN'),
                          (2,3,1.97), (4,4,16.399), (8,5,1.9), (11,6,101)]:
            old = rows[i][j]
            rows[i][j] = val
            write(self.goals, check.GOAL, rows)
            with self.assertRaises(ValueError):
                check.goals(self.root)
            rows[i][j] = old
        write(self.goals, check.GOAL, rows[:-1])
        with self.assertRaises(ValueError):
            check.goals(self.root)

    def test_cutoff(self):
        src, dst = self.root/'in.csv', self.root/'out.csv'
        write(src, 'record,cum,price', [('2021-12-30','2021-12-29','1'),
                                         ('2021-12-31','2021-12-30','not_used'),
                                         ('2021-12-29','2022-01-03','not_used')])
        count, digest = export(src, dst, ('record','cum'))
        self.assertEqual((count, digest), (1, check.sha(dst)))
        self.assertNotIn('not_used', dst.read_text())
