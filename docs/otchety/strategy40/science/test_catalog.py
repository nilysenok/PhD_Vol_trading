"""Offline checks for source identities, provenance and the reader-facing catalog."""
from collections import Counter
import csv
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
try:
    from science import catalog as lib
finally:
    sys.path.pop(0)


class View(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=[]
        self.sources=[]
        self.labels=0

    def handle_starttag(self,tag,attrs):
        fields=dict(attrs)
        if tag=='details':
            self.ids.append(fields['id'])
        if tag=='a':
            self.sources.append(fields['href'])
        if tag=='dt':
            self.labels+=1


class Selection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.chosen,cls.topics=lib.select()
        cls.rows=list(csv.DictReader((lib.HERE/'registry.csv').read_text().splitlines()))

    def test_sizes_and_aliases(self):
        self.assertEqual(len(self.rows),186)
        self.assertEqual(Counter(i[:2] for i in self.chosen),dict.fromkeys(lib.TAGS,40))
        counts=Counter(r['status'] for r in self.rows)
        self.assertEqual([counts[k] for k in ('included','reserve','prior')],[160,5,2])
        for r in self.rows:
            if r['status'].startswith('S'):
                self.assertIn(r['status'],self.raw)
                self.assertNotEqual(r['id'],r['status'])
        self.assertEqual(lib.ALIASES['S5-20'],'S2-32')
        self.assertEqual(lib.ALIASES['S2-32'],'prior')

    def test_scope_and_sources(self):
        self.assertEqual(Counter(r['evidence'] for r in self.chosen.values()),
                         dict(full=42,partial=115,abstract=3))
        self.assertEqual({k for k,r in self.chosen.items() if r['evidence']=='abstract'},
                         {'S3-24','S5-08','S5-30'})
        self.assertEqual(sum(bool(lib.doi(r)) for r in self.chosen.values()),151)
        self.assertEqual(sum(bool(lib.manuscript(r)) for r in self.chosen.values()),60)
        saved=lib.stored()
        for r,_,_ in self.raw.values():
            for d in (lib.doi(r),lib.manuscript(r)):
                if d:
                    self.assertEqual(d,saved[d]['doi'])

    def test_registry_consistency(self):
        self.assertEqual(lib.index(self.raw,self.chosen,self.topics),
                         (lib.HERE/'registry.csv').read_text())
        for row in self.rows:
            path=lib.HERE/row['file']
            card=json.loads(path.read_text().splitlines()[int(row['line'])-1])
            self.assertEqual(self.raw[row['id']][0],card)
            encoded=json.dumps(card,ensure_ascii=False,sort_keys=True).encode()
            self.assertEqual(row['sha256'],sha256(encoded).hexdigest())

    def test_view(self):
        text=lib.page(self.chosen,self.topics)
        self.assertEqual(text,(lib.HERE/'catalog.html').read_text())
        view=View()
        view.feed(text)
        self.assertEqual(view.ids,sorted(self.chosen))
        self.assertEqual(view.labels,len(lib.LABELS)*160)
        self.assertTrue(all(v['url'] in view.sources for v in self.chosen.values()))
        self.assertNotIn('@@',text)

    def test_same_title_same_work(self):
        a,b=(self.chosen[i] for i in ('S2-01','S3-01'))
        with self.assertRaises(ValueError):
            lib.distill({'a':a,'b':dict(b,title='  '+a['title'].upper()+'!')})
        with self.assertRaises(ValueError):
            lib.distill({'a':a,'b':dict(b,url=a['url'].upper())})

    def test_arxiv_alias(self):
        a,b=(self.chosen[i] for i in ('S6-25','S3-01'))
        with self.assertRaises(ValueError):
            lib.distill({'a':a,'b':dict(b,locator='https://arxiv.org/abs/1811.06766v1')})

    def test_bad_card(self):
        a=self.chosen['S2-01']
        for field in lib.COLS:
            with self.assertRaises(ValueError):
                lib.distill({'update':dict(a,**{field:''})})
        for change in (dict(url='javascript:alert(0)'),dict(locator='Нет ссылки'),
                       dict(year='дата'),dict(evidence='unknown')):
            with self.assertRaises(ValueError):
                lib.distill({'update':dict(a,**change)})


if __name__=='__main__':
    unittest.main()
