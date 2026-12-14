"""Offline checks. No external requests."""
from datetime import date
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from audit import fetch
from chronology import schedule


class TestArchive(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.client.get.return_value = SimpleNamespace(
            status_code=200,
            content=(b"RUSSIAN RUBLE - CHICAGO MERCANTILE EXCHANGE Code-089741\n"
                     b"FUTURES ONLY POSITIONS AS OF 01/03/17\n"
                     b"RUB 2,500,000  OPEN INTEREST: SPREAD\n"
                     b"CHANGES FROM 12/27/16\nUpdated January \r\n6, 2017"))
        self.day = date(2017, 1, 3)

    def test_bounds(self):
        for d in (date(2013, 12, 31), date(2019, 12, 31)):
            with self.assertRaises(ValueError):
                fetch(self.client, d)
        with self.assertRaises(ValueError):
            fetch(self.client, date(2019, 12, 30), long_form=True)
        self.client.get.assert_not_called()

    @patch("audit.time.sleep")
    def test_parse(self, _):
        result = fetch(self.client, self.day)
        self.assertEqual(result["report"], "2017-01-03")
        self.assertEqual(result["previous"], "2016-12-27")
        self.assertEqual(result["updated"], "2017-01-06")
        self.assertEqual(result["code"], "089741")
        self.assertFalse(self.client.get.call_args.kwargs["allow_redirects"])
        self.client.get.return_value.content += b"\nUpdated January 7, 2017"
        self.assertEqual(fetch(self.client, self.day)["updated"], "")

    @patch("audit.time.sleep")
    def test_deny(self, _):
        self.client.get.return_value.status_code = 403
        with self.assertRaises(RuntimeError):
            fetch(self.client, self.day)

    def test_known_dates(self):
        release = list(schedule())
        self.assertEqual(release[1][-1], date(2019, 2, 1))
        self.assertEqual(release[-1][-1], date(2019, 3, 8))
        for t, _, d in release:
            self.assertLess(t, d)
            self.assertIn(d.weekday(), (1, 4))


if __name__ == "__main__":
    unittest.main()
