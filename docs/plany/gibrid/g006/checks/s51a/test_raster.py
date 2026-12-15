import unittest,hashlib,datetime
import numpy as np
from raster import anchors,segment,quantize,availability,validate_body,Unresolved

def picture(zoom=3):
 rgb=np.full((200*zoom,300*zoom,3),255,dtype=np.uint8)
 yy,xx=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
 for x,y in ((90,140),(100,140),(110,140),(100,120),(190,140),(200,140),(200,130),(200,120)):
  circle=(xx-(x*zoom-.5))**2+(yy-(y*zoom-.5))**2<=(2*zoom)**2
  rgb[circle]=[30,60,130]
 rgb[40*zoom:145*zoom,145*zoom:146*zoom]=0 # thin nonpoint object
 rgb[42*zoom:46*zoom,70*zoom:74*zoom]=0 # square nonpoint
 return rgb
CAL=dict(centers={2014:100,2015:200},gap=100,y0=140,rate_scale=20,year_y=170)
class Tests(unittest.TestCase):
 def test_availability(self):
  self.assertEqual(availability('20141231235959'),'2015-01-02T00:00:00Z')
  self.assertEqual(availability('20160228235959'),'2016-03-01T00:00:00Z')
 def test_sha_and_capture(self):
  raw=b'%PDF-fake';h=hashlib.sha256(raw).hexdigest();u='https://web.archive.org/web/20140320124134id_/http://example/file.pdf'
  validate_body(raw,h,u,'20140320124134')
  with self.assertRaises(Unresolved):validate_body(raw,'0'*64,u,'20140320124134')
  with self.assertRaises(Unresolved):validate_body(raw,h,u,'20140320124135')
 def test_grid(self):
  self.assertEqual(quantize(140,140,20,2)[0],0)
  self.assertEqual(quantize(135,140,20,2)[0],2)
  with self.assertRaises(Unresolved):quantize(137.5,140,20,2)
 def test_tolerance(self):
  self.assertEqual(quantize(140-.625,140,20,1)[0],0)
  with self.assertRaises(Unresolved):quantize(140-.626,140,20,1)
 def test_two_columns_and_repeat(self):
  table,diag=segment(picture(),3,CAL,1)
  self.assertEqual(table,{2014:{0:3,8:1},2015:{0:2,4:1,8:1}})
  self.assertEqual([x['accepted'] for x in diag.values()],[4,4])
 def test_two_resolutions(self):
  a,_=segment(picture(3),3,CAL,1);b,_=segment(picture(5),5,CAL,1)
  self.assertEqual(a,b)
 def test_foreign_objects(self):
  rgb=picture();rgb[42*3:46*3,70*3:74*3]=[30,60,130]
  table,d=segment(rgb,3,CAL,1)
  self.assertGreater(d[2014]['rejected_objects'],0);self.assertEqual(sum(table[2014].values()),4)
 def test_missing_points(self):
  with self.assertRaises(Unresolved):segment(np.full((600,900,3),255,dtype=np.uint8),3,CAL,1)
 def test_non_grid_points(self):
  cal=dict(CAL);cal['y0']=141.25
  with self.assertRaises(Unresolved):segment(picture(),3,cal,1)
 def test_anchors_and_upper_panel(self):
  words=[]
  for y in (20,170):
   for year,x in ((2014,100),(2015,200),(2016,300)):words.append((x-10,y-2,x+10,y+2,str(year)))
  for v in np.arange(0,5.1,.5):
   y=140-20*v;words.append((380,y-2,390,y+2,str(float(v))))
  a=anchors(words,400,2014)
  self.assertEqual(a['centers'],{2014:100,2015:200});self.assertEqual(a['y0'],140);self.assertEqual(a['rate_scale'],20)
 def test_light_blue_markers(self):
  rgb=picture();rgb[rgb[:,:,2]==130]=[149,182,212]
  table,d=segment(rgb,3,CAL,1)
  self.assertEqual(table,{2014:{0:3,8:1},2015:{0:2,4:1,8:1}})
 def test_dark_grid_crossing_blue_markers(self):
  rgb=picture();region=rgb[139*3:140*3,70*3:130*3];region[np.all(region==255,axis=2)]=0
  table,d=segment(rgb,3,CAL,1)
  self.assertEqual(table,{2014:{0:3,8:1},2015:{0:2,4:1,8:1}})
 def test_grayscale_markers(self):
  rgb=picture();rgb[rgb[:,:,2]==130]=[60,60,60]
  table,d=segment(rgb,3,CAL,1)
  self.assertEqual(table,{2014:{0:3,8:1},2015:{0:2,4:1,8:1}})
 def test_touching_row(self):
  zoom=3;rgb=np.full((200*zoom,300*zoom,3),255,dtype=np.uint8)
  yy,xx=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
  for center,y in ((100,140),(200,130)):
   for offset in range(16):
    x=center-30+4*offset
    mask=(xx-(x*zoom-.5))**2+(yy-(y*zoom-.5))**2<=(2*zoom)**2
    rgb[mask]=[149,182,212]
  table,d=segment(rgb,3,CAL,1)
  self.assertEqual(table,{2014:{0:16},2015:{4:16}})
 def test_small_and_large_chains_two_resolutions(self):
  for n in (2,3,17):
   for zoom in (3,5):
    rgb=np.full((200*zoom,300*zoom,3),255,dtype=np.uint8)
    yy,xx=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
    for center,y in ((100,140),(200,130)):
     for offset in range(n):
      x=center-(n-1)*2+4*offset
      mask=(xx-(x*zoom-.5))**2+(yy-(y*zoom-.5))**2<=(2*zoom)**2
      rgb[mask]=[149,182,212]
    table,d=segment(rgb,zoom,CAL,1)
    self.assertEqual(table,{2014:{0:n},2015:{4:n}})
 def test_black_grid_overpaint(self):
  rgb=picture();rgb[139*3:140*3,70*3:130*3]=0
  table,d=segment(rgb,3,CAL,1)
  self.assertEqual(table,{2014:{0:3,8:1},2015:{0:2,4:1,8:1}})
 def test_white_vertical_gap_not_joined(self):
  zoom=5;rgb=np.full((200*zoom,300*zoom,3),255,dtype=np.uint8)
  yy,xx=np.ogrid[:rgb.shape[0],:rgb.shape[1]]
  cal=dict(CAL);cal['rate_scale']=40
  for x in (100,200):
   for y in (140,135):
    mask=(xx-(x*zoom-.5))**2+(yy-(y*zoom-.5))**2<=(2*zoom)**2
    rgb[mask]=[149,182,212]
  table,d=segment(rgb,zoom,cal,1)
  self.assertEqual(table,{2014:{0:1,1:1},2015:{0:1,1:1}})
 def test_no_axis(self):
  with self.assertRaises(Unresolved):anchors([],400,2014)
 def test_year_required(self):
  words=[(0,0,10,5,'2014')]
  with self.assertRaises(Unresolved):anchors(words,400,2014)
if __name__=='__main__':unittest.main()
