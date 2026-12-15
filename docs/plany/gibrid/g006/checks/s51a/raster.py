"""Independent S51-A raster markers; vector drawings are never inspected."""
import re,datetime as dt,hashlib,urllib.parse
import numpy as np
from scipy import ndimage
class Unresolved(Exception):
 def __init__(self,reason):self.reason=reason

def availability(capture):
 d=dt.datetime.strptime(capture,'%Y%m%d%H%M%S').replace(tzinfo=dt.timezone.utc)
 return (d.date()+dt.timedelta(days=2)).isoformat()+'T00:00:00Z'
def validate_body(raw,expected,url,capture):
 if '/web/'+capture+'id_/' not in url:raise Unresolved('changed_capture')
 if not raw.startswith(b'%PDF-') or hashlib.sha256(raw).hexdigest()!=expected:raise Unresolved('sha_or_pdf')

def group_near(items,key,tol):
 groups=[]
 for item in sorted(items,key=key):
  if groups and abs(key(item)-np.mean([key(x) for x in groups[-1]]))<=tol:groups[-1].append(item)
  else:groups.append([item])
 return groups

def anchors(words,width,release_year):
 years=[w for w in words if re.fullmatch(r'20[0-9]{2}',w[4])]
 possible=[]
 for g in group_near(years,lambda w:(w[1]+w[3])/2,3):
  values={int(w[4]):w for w in g}
  if release_year in values and release_year+1 in values and len(values)>=3:
   ordered=sorted(values.items());xs=np.array([(w[0]+w[2])/2 for y,w in ordered])
   gaps=np.diff(xs)
   if np.all(gaps>30) and np.ptp(gaps)<.5*np.median(gaps):possible.append((g,values))
 if not possible:raise Unresolved('year_anchors')
 g,values=max(possible,key=lambda v:np.mean([(w[1]+w[3])/2 for w in v[0]]))
 year_y=float(np.mean([(w[1]+w[3])/2 for w in g]))
 ordered=sorted(values.items());xs=np.array([(w[0]+w[2])/2 for y,w in ordered]);gap=float(np.median(np.diff(xs)))
 numeric=[w for w in words if re.fullmatch(r'-?[0-9]+(?:\.[0-9]+)?',w[4]) and -1<=float(w[4])<=10 and w[2]>.8*width and (w[1]+w[3])/2<year_y]
 fits=[]
 for gg in group_near(numeric,lambda w:w[2],4):
  zeros=[w for w in gg if float(w[4])==0];fives=[w for w in gg if float(w[4])==5]
  for z in zeros:
   y0=(z[1]+z[3])/2
   above=[w for w in fives if (w[1]+w[3])/2<y0]
   if not above:continue
   five=max(above,key=lambda w:(w[1]+w[3])/2);y5=(five[1]+five[3])/2;scale=(y0-y5)/5
   ticks=[w for w in gg if y5-1<=(w[1]+w[3])/2<=y0+1]
   if scale>8 and len(ticks)>=6 and all(abs(((y0-(w[1]+w[3])/2)/scale)-float(w[4]))<.025 for w in ticks):fits.append((gg,y0,scale))
 if not fits:raise Unresolved('rate_axis_anchors')
 gg,y0,rate_scale=max(fits,key=lambda v:(np.mean([w[2] for w in v[0]]),v[1]))
 centers={year:(values[year][0]+values[year][2])/2 for year in (release_year,release_year+1)}
 return dict(year_y=year_y,y0=float(y0),rate_scale=float(rate_scale),centers=centers,gap=gap)

def quantize(y,y0,scale,step):
 rate8=8*(y0-y)/scale;nearest=int(np.floor(rate8/step+.5))*step
 if abs(rate8-nearest)>step/4:raise Unresolved('grid_residual')
 return nearest,float(abs(rate8-nearest))

def segment(rgb,zoom,cal,step):
 result={};diag={}
 for year,x in cal['centers'].items():
  left=max(0,int(np.floor((x-cal['gap']/2)*zoom)));right=min(rgb.shape[1],int(np.ceil((x+cal['gap']/2)*zoom)))
  top=max(0,int(np.floor((cal['y0']-5.3*cal['rate_scale'])*zoom)))
  bottom=min(rgb.shape[0],int(np.ceil(min(cal['year_y']-4,cal['y0']+.32*cal['rate_scale'])*zoom)))
  crop=rgb[top:bottom,left:right,:3]
  # Dark ink OR blue chroma covers light blue markers; no vector geometry.
  lum=.2126*crop[:,:,0]+.7152*crop[:,:,1]+.0722*crop[:,:,2]
  channels=crop.astype(np.int16)
  blue=(channels[:,:,2]-channels[:,:,0]>15)&(channels[:,:,2]-channels[:,:,1]>8)
  # Preserve filled blue circles independently from intersecting black grid.
  color_mode="blue_only" if np.any(blue) else "grayscale_dark"
  bridge=np.zeros_like(blue)
  if np.any(blue):
   above=np.zeros_like(blue);below=np.zeros_like(blue)
   for shift in range(1,max(1,int(1.2*zoom))+1):
    above[shift:]|=blue[:-shift];below[:-shift]|=blue[shift:]
   bridge=(lum<170)&above&below
  mask=(blue|bridge) if np.any(blue) else lum<170
  labels,n=ndimage.label(mask);slices=ndimage.find_objects(labels)
  counts={};accepted=0;unresolved=0;rejected=0;max_residual=0.;deblended=0
  for label,sl in enumerate(slices,1):
   if sl is None:continue
   hh=sl[0].stop-sl[0].start;ww=sl[1].stop-sl[1].start
   w,h=ww/zoom,hh/zoom
   local=labels[sl]==label
   if sl[0].start==0 or sl[0].stop==crop.shape[0] or sl[1].start==0 or sl[1].stop==crop.shape[1]:
    if 1.5<=h<=7:unresolved+=1
    else:rejected+=1
    continue
   center_rows=[]
   if 1.5<=h<=7 and w>1.5*h:
    # Resolve a horizontal chain by independent distance-transform maxima.
    distance=ndimage.distance_transform_edt(np.pad(local,1))[1:-1,1:-1]
    size=max(3,2*int(.8*zoom)+1)
    maxima=(distance==ndimage.maximum_filter(distance,size=size,mode='constant'))&(distance>=.28*hh)
    peaks,npk=ndimage.label(maxima)
    points=[ndimage.center_of_mass(maxima,peaks,j) for j in range(1,npk+1)]
    points=sorted(points,key=lambda q:q[1])
    if len(points)<2:rejected+=1;continue
    gaps=np.diff([x for y,x in points])
    if np.ptp([y for y,x in points])>.25*hh or not np.all((gaps>=.55*hh)&(gaps<=1.5*hh)):
     unresolved+=1;continue
    center_rows=[q[0] for q in points];deblended+=1
   elif 1.5<=min(w,h)<=7 and max(w,h)<=8:
    fill=float(local.mean());aspect=ww/hh
    corners=sum(bool(local[a,b]) for a,b in ((0,0),(0,-1),(-1,0),(-1,-1)))
    if not (.7<=aspect<=1.4 and fill>=.55 and corners<=1):rejected+=1;continue
    ys,xx=np.nonzero(local);center_rows=[float(ys.mean())]
   else:rejected+=1;continue
   for cy_local in center_rows:
    cy=(top+sl[0].start+cy_local+.5)/zoom
    try:rate8,res=quantize(cy,cal['y0'],cal['rate_scale'],step)
    except Unresolved:unresolved+=1;continue
    counts[rate8]=counts.get(rate8,0)+1;accepted+=1;max_residual=max(max_residual,res)
  if not accepted:raise Unresolved('no_raster_markers')
  if unresolved:raise Unresolved('ambiguous_raster_markers')
  result[year]=counts;diag[year]=dict(accepted=accepted,unresolved=unresolved,rejected_objects=rejected,max_grid_residual=max_residual,color_mode=color_mode,deblended_chains=deblended,black_gap_repair_pixels=int(bridge.sum()))
 return result,diag
