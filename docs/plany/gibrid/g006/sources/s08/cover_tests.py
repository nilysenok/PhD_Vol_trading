import unittest
from cover_audit import classify, normalize, ordered


class TestTitle(unittest.TestCase):
    def test_geometric_order(self):
        def line(y,x,t):
            box=(x,y,x+12,y+4)
            return dict(bbox=box,spans=[dict(bbox=box,text=t)])
        block=dict(type=0,lines=[line(88,10,"Short-Term Energy Outlook"),
            line(12,65,"Winter Fuels Outlook (STEO)"),
            line(12,10,"Short-Term Energy and"),line(4,10,"October 2014")])
        r=classify("2014-10",ordered([block],100))
        self.assertEqual((r["title"],r["later_standard"],r["lower_standard"]),("winter",1,1))

    def test_season(self):
        r=classify("2015-04",[(0.2,0,normalize("APRIL 2015 Short‐term Energy and Summer Fuels Outlook (STEO)"))])
        self.assertEqual(r["title"],"summer")

    def test_missing_month(self):
        for text in ["April 2014 Short-term energy Outlook","April 2015 Short-term energy and Summer Fuels Outlook"]:
            self.assertEqual(classify("2015-04",[(0.2,0,normalize(text))])["title"],"unknown")

    def test_footer_only(self):
        r=classify("2015-04",[(.2,0,"april 2015"),(.6,0,"short term energy outlook")])
        self.assertEqual(r["title"],"unknown")


if __name__=="__main__":
    unittest.main()
