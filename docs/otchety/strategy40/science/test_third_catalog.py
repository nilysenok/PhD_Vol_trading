"""Checks on the third bibliography and both earlier catalogues, entirely offline."""
from collections import Counter
import json
import unittest

if __package__:
    from . import third_catalog as t
else:
    import third_catalog as t


class ThirdSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw, cls.selected, cls.tags = t.build()
        cls.refs = {v['doi']: v for v in map(json.loads,t.SOURCE.read_text().splitlines())}

    def test_inventory(self):
        older,selection,tags = t.previous.build()
        self.assertEqual(len(self.selected),280)
        self.assertEqual(len(self.raw),306)
        for new,old in [(self.raw,older),(self.selected,selection),(self.tags,tags)]:
            self.assertEqual({k:v for k,v in new.items() if not k.startswith('S3-09-')},old)
        self.assertEqual(Counter(r['evidence'] for r in self.selected.values()),
                         dict(full=42,partial=230,abstract=8))
        t.main()

    def test_mismatches(self):
        for i in [1,2,3,11,21,31,40]:
            name='S3-09-%02d'%i
            r=self.selected[name]
            for field in ('authors','year','title','url'):
                with self.assertRaises(ValueError):
                    t.verify_reference(name,dict(r,**{field:'bad'}),self.refs)
            doi=t.base.doi(r)
            bad={**self.refs,doi:dict(self.refs[doi],provider='wrong')}
            with self.assertRaises(ValueError):
                t.verify_reference(name,r,bad)

    def test_version(self):
        name='S3-09-11'
        d=t.SSRN
        for changes in [dict(title='other'),dict(dates={'issued':2021})]:
            with self.assertRaises(ValueError):
                t.verify_reference(name,self.selected[name],{**self.refs,d:dict(self.refs[d],**changes)})

    def test_labels(self):
        page=t.render(self.selected,self.tags)
        self.assertNotIn('@@',page)
        self.assertEqual(page.count('<details id="S3-09-'),40)
        self.assertEqual(page.count('<details id='),280)
        self.assertIn('value="3"',page)
