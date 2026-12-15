from parser51 import read
from geometry import quant
from test import Test
import fitz,unittest


class Signed(unittest.TestCase):
    def test_signed(self):
        for z in (-2,-1,0,1,2):
            for d in (-1,1):
                self.assertEqual(quant(z+d*.25,'2015-09-17'),z)
                self.assertRaises(ValueError,quant,z+d*.2501,'2015-09-17')
                self.assertEqual(quant(2*z+d*.50,'2014-06-18'),2*z)
                self.assertRaises(ValueError,quant,2*z+d*.501,'2014-06-18')

    def test_figure(self):
        with fitz.open() as pdf:
            pg=pdf.new_page(width=612,height=792)
            pg.insert_text((100,80),'Figure 2.',fontsize=10)
            for k in range(-1,7):
                y=545-32*k
                pg.draw_line((90,y),(520,y))
                pg.insert_text((525,y+3),str(k),fontsize=8)
            for x,t in ((150,'2015'),(250,'2016')):
                pg.insert_text((x-9,600),t,fontsize=8)
                pg.insert_text((x-9,250),t,fontsize=8)
                pg.draw_circle((x,300),2,fill=(0,0,1))
                for q in (-1,0,1):
                    pg.draw_circle((x,545-4*q),1.6,fill=(0,0,1))
                pg.draw_rect((x-5,552,x-3,554),fill=(0,0,1))
                pg.draw_circle((x,609),2,fill=(0,0,1))
            pg.insert_text((405,680),'2016',fontsize=8)
            pg.draw_circle((350,549),1.6,fill=(0,0,1))
            self.assertEqual(read(pg,'2015-09-17')['rows'],
                             [[y,q,1] for y in (2015,2016) for q in (-1,0,1)])
            pg.draw_circle((200,549),1.6,fill=(0,0,1))
            self.assertRaises(ValueError,read,pg,'2015-09-17')


unittest.main(verbosity=2)
