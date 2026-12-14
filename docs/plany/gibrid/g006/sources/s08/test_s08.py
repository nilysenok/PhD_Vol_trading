import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace
import audit


class TestArchive(unittest.TestCase):
    def test_seasonal(self):
        from seasonal import seasonal
        from summarize import wti
        self.assertTrue(seasonal("2015-04","April 2015 Short-Term Energy and Summer Fuels Outlook (STEO)"))
        self.assertFalse(seasonal("2015-10","October 2015 Short-Term Energy and Summer Fuels Outlook (STEO)"))
        event=dict(slot="2015-04",page=16,kind="window",evidence="oil_option",dates="Apr. 2, 2015")
        self.assertEqual(wti("2015-04",[event]),("2015-04-02","16","explicit"))
        self.assertEqual(wti("2015-04",[event,dict(event,dates="Apr. 3, 2015")])[-1],"ambiguous")

    def test_limit(self):
        for slot in ("2013-12","2020-01","2019-13"):
            with self.assertRaises(ValueError):
                list(audit.names(slot))
        self.assertEqual(len(list(audit.names("2017-09"))),4)

    def test_title(self):
        self.assertFalse(audit.cover("2015-02", ""))
        self.assertFalse(audit.cover("2015-02", "January 2015 Short-Term Energy Outlook"))
        self.assertTrue(audit.cover("2015-02", "February 2015 Short-Term Energy Outlook"))
        self.assertEqual(audit.inspect("2015-02",b"",None)[0]["state"],"unreadable")

    def test_from_footnote(self):
        t = "This was updated on January 11, 2018. It was originally published on January 9, 2018."
        rows = list(audit.scan("2018-01", [t]))
        self.assertEqual(rows[0]["dates"], "January 11, 2018|January 9, 2018")
        self.assertEqual(rows[0]["kind"], "word")

    def test_disclaimers(self):
        t = "Prepared January 2, 2018. Other agency released figures January 3, 2018."
        rows = list(audit.scan("2018-01", [t]))
        self.assertEqual({r["kind"] for r in rows},{"word"})
        self.assertIsNone(audit.timestamp("D:20180101100000").tzinfo)

    def test_windows(self):
        t = "WTI options five-day period ending January 2 and five trading days ending Jan. 5, 2019"
        rows = list(audit.scan("2019-01",[t]))
        self.assertEqual([r["dates"] for r in rows],["January 2","Jan. 5, 2019"])

    @patch("audit.time.sleep")
    def test_block(self, _):
        session=Mock()
        session.get.return_value=SimpleNamespace(status_code=403)
        row,_ = audit.download("2015-02",session,Mock(),None)
        self.assertEqual(row["state"],"denied")
        self.assertEqual(session.get.call_count,1)
        self.assertFalse(session.get.call_args.kwargs["allow_redirects"])


if __name__=="__main__":
    unittest.main()
