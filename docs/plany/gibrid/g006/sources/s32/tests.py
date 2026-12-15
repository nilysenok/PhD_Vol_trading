import unittest
from inventory import available,parse,isolate,audit,digest,dt,DAY,read_verified,HERE

early=b'date,value\n2014-01-01,10.0000\n2016-12-31,10.30\n'
late=b'2017-01-01,10.30\n2018-12-31,20\n'
class Boundary(unittest.TestCase):
    def test_exact_hash(self):
        self.assertEqual(digest(isolate(early+late)[2016]),'8a9b7fc1d82e3886649127d0baf7f265b122f920359effb9f4456cf67d552e57')
    def test_replace_delete(self):
        for suffix in [late,b'',b'2017-01-01,15\n',b'2017-03-01,\xff,?not a rate\x00\n']:
            block=isolate(early+suffix)[2016]
            self.assertEqual(block,early)
            self.assertEqual(parse(block,2016),parse(early,2016))
    def test_opaque(self):
        big=early+late
        for suffix in [b'',b'2019-01-01,0\n',b'2019-01-01,\xff,?not a rate\x00\n']:
            self.assertEqual(isolate(big+suffix)[2018],big)
    def test_order(self):
        for suffix in [b'2015-03-01,2\n',b'2016-12-31,3\n',b'2019-02-01,X\n2019-01-31,b\n']:
            self.assertRaises(ValueError,isolate,early+suffix)
    def test_limits(self):
        self.assertRaises(ValueError,parse,early+late,2016)
        self.assertRaises(ValueError,isolate,b'date,value\n2013-12-31,1\n')
        self.assertRaises(ValueError,parse,b'date,value\n2015-02-29,1\n',2016)
    def test_prices(self):
        for price in [b'',b'-1.0',b'0',b'NaN',b'inf',b'1,2']:
            self.assertRaises(ValueError,parse,b'date,value\n2015-01-01,'+price+b'\n',2016)
    def test_delay(self):
        s=dt.date(2016,3,1)
        for age in [0,1,2,3,10,11]:
            d=s-age*DAY
            self.assertEqual(list(available([d],s,s)),[(s,d if 2<=age<=10 else None)])
        self.assertEqual(list(available([],s,s)),[(s,None)])
        self.assertEqual(list(available([s-8*DAY,s-3*DAY,s-DAY],s,s)),[(s,s-3*DAY)])
    def test_year(self):
        sample=parse(b'date,value\n2014-12-31,1\n2015-01-01,1.00\n2016-12-31,3\n',2016)
        total,a,b,c=list(audit(sample,2016))
        self.assertEqual((total['new'],a['new'],b['new'],c['new']),(2,0,2,0))
        self.assertEqual((a['new_by_fix'],b['new_by_fix'],c['new_by_fix']),(1,1,0))
        self.assertEqual((b['equal_cross'],b['equal'],c['days']),(1,0,366))
    def test_sha_reject(self):
        self.assertRaises(ValueError,read_verified,HERE/'tests.py','0'*64)
    def test_no_later_records(self):
        rows=parse(early,2016)
        self.assertEqual(len(rows),2)
        self.assertEqual(str(rows[-1][1]),'10.30')
if __name__=='__main__':
    unittest.main(verbosity=2)
