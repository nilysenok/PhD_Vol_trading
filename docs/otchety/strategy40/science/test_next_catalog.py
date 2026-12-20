"""Regression checks for the next two sets of work. All inputs are local."""
import copy
from collections import Counter
import json
import unittest

if __package__:
    from . import next_catalog as n
else:
    import next_catalog as n


class CatalogUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.selected, cls.tags = n.build()
        cls.metadata = {i['doi']:i for i in map(json.loads, n.SOURCE.read_text().splitlines())}

    def test_artifacts(self):
        n.main()
        old = n.base.select()[1]
        self.assertEqual(len(old),160)
        self.assertTrue(old.items() <= self.selected.items())
        new = [r for key,r in self.selected.items() if key not in old]
        self.assertEqual(Counter(r['evidence'] for r in new), {'partial':76,'abstract':4})
        self.assertEqual(Counter(r['evidence'] for r in self.selected.values()),
                         {'partial':191,'abstract':7,'full':42})

    def test_alias(self):
        first, second = 'S3-08-03', 'S2-11-02'
        for field in ('url','locator','title'):
            fake = dict(self.selected[second])
            fake[field] = self.selected[first][field]
            with self.assertRaises(ValueError):
                n.base.distill({first:self.selected[first],second:fake})

    def test_reject_bad_metadata(self):
        for key in ('S2-11-16','S3-08-02','S3-08-12'):
            row = self.selected[key]
            for field in ('authors','year','title','url'):
                with self.assertRaises(ValueError):
                    n.bibliographic(key,dict(row, **{field:'bad'}),self.metadata)
        tamper = copy.deepcopy(self.metadata)
        tamper[n.RU]['provider'] = 'Crossref'
        with self.assertRaises(ValueError):
            n.bibliographic('S3-08-02',self.selected['S3-08-02'],tamper)

    def test_html(self):
        html = n.render(self.selected,self.tags)
        self.assertIn('id="wave"',html)
        self.assertNotIn('@@',html)
        for key in self.selected:
            self.assertEqual(html.count('<details id="'+key+'" '),1)
