import unittest
from audit import *


def row(day,k='x',t='080000',s='09',mime='application/pdf'):
    return [day+t,'http://'+HOST+PATH[s],mime,k]


class Audit(unittest.TestCase):
    def test_digest(self):
        a=row('20141228')
        data={'09':[row('20150101'),a,a,row('20141228',t='110000'),
             row('20141229',''),row('20141229','-'),row('20141228',mime='text/html')],
             '10':[row('20141228',s='10'),row('20150101','y',s='10')]}
        stats,common,cuts,_=derive(data)
        self.assertEqual(stats[0],['09',2014,6,5,3,2,1,1,2,3,2,1,1,1,1,1])
        self.assertEqual(stats[1][-3:],[1,0,0])
        self.assertEqual(common[:2],[[2014,1,1,1,1],[2015,1,1,0,1]])
        self.assertEqual(cuts[0][2:8],[1,1,1,1,1,1])

    def test_timing(self):
        self.assertEqual(morning('20141230').isoformat(),'2015-01-01T09:00:00+03:00')
        self.assertEqual(morning('20140310').isoformat(),'2014-03-12T09:00:00+04:00')
        self.assertEqual(morning('20160228').day,1)
        data={s:[row('20141230',s=s)] for s in PATH}
        self.assertEqual(derive(data)[2][0][2:8],[0]*6)

    def test_prefix(self):
        early={s:[row('20150102',s=s)] for s in PATH}
        for change in ('x','other'):
            later={s:[row('20161231',change,s=s)]+early[s] for s in PATH}
            self.assertEqual(derive(early)[2][:5],derive(later)[2][:5])
        self.assertEqual(len(derive(early)[2]),18)
        self.assertEqual(derive(early)[2][-1][-2:],[16,0])

    def test_guards(self):
        r=row('20140101')
        self.assertEqual(valid('09',[KEYS,r]),[r])
        for bad in ([KEYS,row('20131231')],[KEYS,row('20200101')],
                    [KEYS,row('20190229')],[KEYS,row('20160101',s='10')],
                    [KEYS]+[r]*10000,[KEYS[:-1],r],[KEYS,r[:3]]):
            self.assertRaises(ValueError,valid,'09',bad)
        for proto in ('http','https'):
            u=proto+'://'+HOST+':80'+PATH['09']
            valid('09',[KEYS,[r[0],u,r[2],r[3]]])
            self.assertRaises(ValueError,valid,'09',[KEYS,[r[0],u+'?',r[2],r[3]]])
        self.assertIsNone(Halt().redirect_request(None))
        self.assertNotIn('collapse',uri('09'))


unittest.main(verbosity=2)
