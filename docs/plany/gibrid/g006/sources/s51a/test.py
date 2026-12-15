import unittest
import fitz
from source import sources, available, check, digest
from geometry import years, quant, circles, count


class Test(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(available('20141231235959'), '2015-01-02T00:00:00Z')
        self.assertEqual(available('20160228050000'), '2016-03-01T00:00:00Z')
        self.assertEqual(years('2014-12-17'), (2014,2015))

    def test_grid(self):
        self.assertEqual(quant(2.5,'2014-06-18'), 2)
        self.assertRaises(ValueError, quant, 1, '2014-06-18')
        self.assertEqual(quant(1.25, '2014-09-17'), 1)
        self.assertRaises(ValueError, quant, 1.25001,'2014-09-17')

    def test_shapes(self):
        with fitz.open() as pdf:
            pg = pdf.new_page()
            for xy in [(99,80),(109,80),(200,72),(300,70)]:
                pg.draw_circle(xy,3, fill=(0,0,1))
            pg.draw_rect((90,71,96,77),fill=(0,1,1))
            pg.draw_circle((110,90),3)
            freq, err = count('2016-01-01', (100,200),100,
                              circles(pg.get_drawings()),lambda y:100-y)
            self.assertEqual(freq,{(2016,20):2,(2017,28):1})
            self.assertEqual(err,0)

    def test_pin(self):
        d,c,u,_ = sources()[0]
        row = (d,c,u,digest(b'%PDFtest'))
        check(row,u,b'%PDFtest')
        self.assertRaises(ValueError,check,row,u,b'%PDFx')
        self.assertRaises(ValueError,check,row,u.replace(c,c[:-1]+'9'),b'%PDFtest')
        self.assertRaises(ValueError,check,(d,'00000000000000',u,row[3]),u,b'%PDFtest')


if __name__ == '__main__':
    unittest.main(verbosity=2)
