"""Synthetic checks only; frozen S51-A parser remains unchanged."""
import sys,unittest,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'s51a'))
from raster import quantize,availability,validate_body,Unresolved,segment,anchors
CAL=dict(centers={2014:100,2015:200},gap=100,y0=140,rate_scale=40,year_y=170)
class Tests(unittest.TestCase):
 def test_negative_zero_positive(self):
  for n in (-1,0,1):self.assertEqual(quantize(140-n*5,140,40,1)[0],n)
 def test_three_levels_both_columns_resolutions(self):
  for zoom in (3,5):
   rgb=np.full((200*zoom,300*zoom,3),255,dtype=np.uint8)
   yy,xx=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
   for x in (100,200):
    for y in (135,140,145):
     mask=(xx-(x*zoom-.5))**2+(yy-(y*zoom-.5))**2<=(2*zoom)**2
     rgb[mask]=[149,182,212]
   table,d=segment(rgb,zoom,CAL,1)
   self.assertEqual(table,{2014:{-1:1,0:1,1:1},2015:{-1:1,0:1,1:1}})
 def test_boundary(self):
  self.assertEqual(quantize(140-1.25,140,40,1)[0],0)
  with self.assertRaises(Unresolved):quantize(140-1.251,140,40,1)
 def test_no_negative_clamp(self):
  self.assertEqual(quantize(145,140,40,1)[0],-1)
 def test_grid_not_redefined(self):
  self.assertEqual(quantize(130,140,40,2)[0],2)
  with self.assertRaises(Unresolved):quantize(135,140,40,2)
 def test_date(self):
  self.assertEqual(availability('20151002221348'),'2015-10-04T00:00:00Z')
  self.assertEqual(availability('20141231235959'),'2015-01-02T00:00:00Z')
 def test_sha_and_capture(self):
  b=b'%PDF-fake';h=hashlib.sha256(b).hexdigest();url='https://web.archive.org/web/20151002221348id_/http://example/file.pdf'
  validate_body(b,h,url,'20151002221348')
  with self.assertRaises(Unresolved):validate_body(b,'0'*64,url,'20151002221348')
  with self.assertRaises(Unresolved):validate_body(b,h,url,'20151002221349')
 def test_signature_labels(self):
  words=[]
  for y in (20,170):
   for year,x in ((2014,100),(2015,200),(2016,300)):words.append((x-10,y-2,x+10,y+2,str(year)))
  for v in np.arange(0,5.1,.5):
   y=140-20*v;words.append((380,y-2,390,y+2,str(float(v))))
  cal=anchors(words,400,2014);self.assertEqual(cal['year_y'],170);self.assertEqual(cal['y0'],140)
 def test_foreign_object_not_dot(self):
  rgb=np.full((600,900,3),255,dtype=np.uint8);rgb[300:312,285:297]=[149,182,212]
  with self.assertRaises(Unresolved):segment(rgb,3,CAL,1)
if __name__=='__main__':unittest.main()
