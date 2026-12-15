import unittest
from pilot import calendar,terminal,pages,routes,parsemods,parsefront,examine,accepted,missing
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
        self.assertEqual(len(r),502)
        self.assertEqual((r[0][0],r[-1][0]),('2015-01-02','2015-12-31'))
        self.assertTrue(all('2015-' in path for _,_,path in r))
    def test_fullcalendar(self):
        actual=[(d,80,int(n)) for d,n in calendar() if n.isdigit()]
        self.assertEqual(len(actual),251)
        self.assertTrue(terminal(actual)['calendar_ok'])
        self.assertFalse(terminal(actual)['full_admission'])
        self.assertFalse(terminal(actual[:-1])['calendar_ok'])
        self.assertFalse(terminal(actual[:-1]+[actual[0]])['calendar_ok'])
        self.assertFalse(terminal(actual[:-1]+[('2015-12-31',81,251)])['calendar_ok'])
        self.assertEqual(len([d for d,n in calendar() if not n.isdigit()]),10)
    def test_books(self):
        issues=pages(168,52375,52603,52373,[(1,'Book I'),(2,'Book II')],[])
        self.assertEqual([x[0] for x in issues],['cover_mismatch','inter_issue','check_parts'])
        self.assertEqual(pages(168,52375,52604,52374,[],[]),[])
    def test_layout(self):
        self.assertRaises(ValueError,parsefront,b'<html><body></body></html>')
        self.assertRaises(ValueError,parsemods,b'<mods xmlns="http://www.loc.gov/mods/v3"/>')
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
