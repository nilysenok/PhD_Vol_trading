import unittest
from pilot import routes,parsemods,parsefront,examine,accepted,missing
DAY='2015-01-02'
def row(x,kind,a,z,title):
    return f"""<relatedItem type="constituent"><titleInfo><title>{title}</title></titleInfo>
    <relatedItem type="otherFormat"/><relatedItem type="otherFormat"/>
    <identifier type="FR Doc No.">{x}</identifier><part><extent><start>{a}</start>
    <end>{z}</end></extent></part><extension><accessId>{x}</accessId>
    <granuleClass>{kind}</granuleClass><agency>ITA</agency><agency>Commerce</agency>
    <tocSubject1>Group</tocSubject1><tocDoc>{title}</tocDoc>
    {'<frDocNumber>'+x+'</frDocNumber>' if kind!='AIDS' else ''}
    </extension></relatedItem>"""
def fake():
    return parsemods(('''<mods xmlns="http://www.loc.gov/mods/v3">
      <originInfo><dateIssued>2015-01-02</dateIssued></originInfo>
      <titleInfo><title>Federal Register Vol. 80, Issue 1</title></titleInfo>
      <part><extent><start>1</start><end>3</end></extent></part>'''+
      row('A','AIDS','i','iv','Aids')+row('2015-12345','NOTICE','1','2','Example')+
      row('2015-23456','RULE','2','3','Correction')+'</mods>').encode())
def front():
    return parsefront(b"""<html><pre>[Federal Register Volume 80, Number 1 (Friday, January 2, 2015)]
ITA
Group
Example, 1-2
Correction, 2-3
</pre></html>""")

class Tests(unittest.TestCase):
    def test_calendar(self):
        r=list(routes())
        self.assertEqual(len(r),522)
        self.assertEqual((r[0][0],r[-1][0]),('2015-01-01','2015-12-31'))
        self.assertTrue(all('2015-' in path for _,_,path in r))
    def test_split(self):
        m=fake()
        self.assertEqual(len(m['rows']),3)
        self.assertEqual(m['rows'][0][1],'AIDS')
        self.assertEqual(m['rows'][1][4],('ITA','Commerce'))
    def test_neighbors(self):
        r=examine(DAY,fake(),front(),{})
        self.assertEqual(r['rows'][1][-1],[[4,1,1,1,1]])
        self.assertEqual(r['rows'][2][-1],[[5,1,1,0,0]])
    def test_correction(self):
        self.assertIn(['possible_revision'],fake()['rows'][2][-1])
    def test_reissue(self):
        seen={}
        examine(DAY,fake(),front(),seen)
        report=examine('2015-01-05',fake(),front(),seen)
        self.assertIn(['duplicate',DAY],report['rows'][1][-2])
    def test_last_page(self):
        self.assertEqual(missing('1','4',fake()['rows']),[4])
    def test_missing(self):
        self.assertIn(['missing_endpoint',True,False],examine(DAY,None,front(),{})['problems'])
    def test_stops(self):
        for status in (301,302,403,429,500,504):
            self.assertRaises(ValueError,accepted,status,'text/html','F')
        self.assertRaises(ValueError,accepted,200,'text/html','M')
        self.assertIsNone(accepted(404,'text/html','F'))
    def test_dtd(self):
        self.assertRaises(ValueError,parsemods,b'<!DOCTYPE xml><mods/>')
if __name__=='__main__':
    unittest.main(verbosity=2)
