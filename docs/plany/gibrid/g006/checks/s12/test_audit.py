import unittest
import audit as m
class Checks(unittest.TestCase):
 def test_scope_and_hosts(self):
  url='https://www.bankofengland.co.uk/-/media/boe/files/inflation-report/2014/february-2014.pdf'
  self.assertTrue(m.allowed(url,2014,2))
  for bad in (url.replace('https:','http:'),url+'?x=1',url+'#p=1',url.replace('.co.uk/','.co.uk.evil/'),url.replace('2014','2020'),url.replace('february','march'),url.replace('/2014/','/../2014/')):self.assertFalse(m.allowed(bad,2014,2))
  self.assertFalse(m.allowed(url,2026,2));self.assertFalse(m.allowed(url,2014,3))
 def test_series_rename_and_title(self):
  base='https://www.bankofengland.co.uk/-/media/boe/files/'
  self.assertTrue(m.allowed(base+'monetary-policy-report/2019/november-2019.pdf',2019,11))
  self.assertFalse(m.allowed(base+'inflation-report/2019/november-2019.pdf',2019,11))
  self.assertTrue(m.cover_ok('INFLATION REPORT\nFebruary 2014',2014,2))
  self.assertFalse(m.cover_ok('Monetary Policy Report November 2019',2014,2))
  self.assertFalse(m.cover_ok('Inflation report November 2019',2019,11))
 def test_terms_and_line_breaks(self):
  self.assertIn('implied volatility',m.candidates('implied vola-\n tility'))
  self.assertIn('option implied',m.candidates('option-\nimplied'))
  self.assertIn('risk reversal',m.candidates('risk\n reversal'))
  self.assertIn('implied volatility',m.candidates('implied volatilities'))
 def test_non_currency_false_positive(self):
  self.assertFalse(m.fx_candidate('Equity option-implied volatility increased.'))
  self.assertFalse(m.fx_candidate('Interest rate risk-neutral density.'))
  self.assertFalse(m.fx_candidate('Sterling and our forecast skew.'))
  self.assertTrue(m.fx_candidate('Sterling options show implied volatility.'))
  self.assertTrue(m.fx_candidate('GBP risk reversal.'))
if __name__=='__main__':unittest.main(verbosity=2)
