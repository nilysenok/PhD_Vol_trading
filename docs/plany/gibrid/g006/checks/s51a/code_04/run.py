"""Sequential in-memory historical PDF raster audit, no source files saved."""
import csv,json,hashlib,re,subprocess,sys,urllib.request
from pathlib import Path
import numpy as np
import fitz
from raster import anchors,segment,availability,validate_body,Unresolved
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[5]
COMMIT='4f7f74fe2';DOC='docs/plany/gibrid/g006/sources/S51_CHECK.md'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path,v):
 with path.open('x') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
def table(path,rows,fields):
 with path.open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
def sources():
 raw=subprocess.check_output(['git','show',COMMIT+':'+DOC],cwd=REPO)
 pattern=r'^\| (20[0-9]{2}-[0-9]{2}-[0-9]{2}) \| \[([^\]]+)\]\((https://web\.archive\.org/web/([0-9]{14})id_/https?://www\.federalreserve\.gov(?::80)?/monetarypolicy/files/fomcprojtabl([0-9]{8})\.pdf)\) \| `([0-9a-f]{64})` \|$'
 matches=re.findall(pattern,raw.decode(),flags=re.M);assert len(matches)==20
 rows=[]
 for release,label,url,capture,day,h in matches:
  assert release.replace('-','')==day and 2014<=int(day[:4])<=2018 and capture<'20200101000000'
  rows.append(dict(release=release,capture=capture,url=url,sha256=h,availability_utc=availability(capture)))
 assert len({r['release'] for r in rows})==20
 return rows,sha(raw)
class RestrictedRedirect(urllib.request.HTTPRedirectHandler):
 def __init__(self,capture,day):self.capture,self.day=capture,day
 def redirect_request(self,req,fp,code,msg,headers,newurl):
  if not re.fullmatch(r'https://web\.archive\.org/web/'+self.capture+r'id_/https?://www\.federalreserve\.gov(?::80)?/monetarypolicy/files/fomcprojtabl'+self.day+r'\.pdf',newurl):raise Unresolved('redirect_outside_exact_source')
  return super().redirect_request(req,fp,code,msg,headers,newurl)
def fetch(r):
 opener=urllib.request.build_opener(RestrictedRedirect(r['capture'],r['release'].replace('-','')))
 with opener.open(r['url'],timeout=45) as response:
  final=response.geturl()
  if '/web/'+r['capture']+'id_/' not in final:raise Unresolved('changed_capture')
  raw=response.read()
 validate_body(raw,r['sha256'],final,r['capture']);return raw

def main():
 tag=sys.argv[1] if len(sys.argv)>1 else '01';assert re.fullmatch('[0-9]{2}',tag)
 out=HERE/('out_'+tag);out.mkdir(exist_ok=False)
 assert (HERE/'SYNTHETIC_PASS.json').exists()
 assert subprocess.check_output(['git','branch','--show-current'],cwd=REPO)==b'gl3-v-gibrid\n'
 inputs,document_sha=sources()
 save(out/'SOURCE_LOCK.json',dict(commit=COMMIT,metadata_document=DOC,metadata_document_sha256=document_sha,inputs=inputs))
 save(out/'CODE_LOCK.json',{n:sha((HERE/n).read_bytes()) for n in ('raster.py','run.py','test_raster.py')})
 frequencies=[];coverage=[];calibrations=[];attempts=[];first=None
 for r in inputs:
  base={k:r[k] for k in ('release','capture','availability_utc')};year=int(r['release'][:4]);step=2 if r['release']<'2014-09-01' else 1
  row=dict(base,status='unknown',reason='',n_current=0,n_next=0,unresolved=0,step_rate8=step,sha256=r['sha256'])
  attempt=dict(release=r['release'])
  try:
   raw=fetch(r)
   document=fitz.open(stream=raw,filetype='pdf');page=document[2]
   cal=anchors(page.get_text('words'),page.rect.width,year)
   versions=[];diagnostics=[]
   for zoom in (3,5):
    pix=page.get_pixmap(matrix=fitz.Matrix(zoom,zoom),colorspace=fitz.csRGB,alpha=False)
    rgb=np.frombuffer(pix.samples,dtype=np.uint8).reshape(pix.height,pix.width,3)
    values,diag=segment(rgb,zoom,cal,step);versions.append(values);diagnostics.append(diag)
    del rgb,pix
   attempt.update(calibration=cal,versions=versions,diagnostics=diagnostics)
   if versions[0]!=versions[1]:raise Unresolved('resolution_disagreement')
   values=versions[0]
   row['n_current']=sum(values[year].values());row['n_next']=sum(values[year+1].values())
   if row['n_current']!=row['n_next']:raise Unresolved('two_column_count_disagreement')
   row['status']='raster_verified_two_resolutions'
   note=page.get_text().lower()
   censor=('37.5' in note or '37,5' in note or '37½' in note)
   calibrations.append(dict(release=r['release'],calibration=cal,diagnostics=diagnostics,lower_boundary_convention_expected=step==2,lower_boundary_text_token_detected=censor))
   for yy,levels in sorted(values.items()):
    for rate8,count in sorted(levels.items()):frequencies.append(dict(base,year=yy,rate8=rate8,count=count))
  except Exception as e:
   reason=e.reason if isinstance(e,Unresolved) else type(e).__name__
   row['reason']=reason;row['unresolved']=1
   if first is None:first=dict(release=r['release'],reason=reason);save(out/'FIRST_STOP.json',first)
  attempt['status']=row['status'];attempt['reason']=row['reason'];attempts.append(attempt)
  coverage.append(row)
  print(r['release'],row['status'],row['reason'],flush=True)
 table(out/'FREQUENCIES.csv',frequencies,['release','capture','availability_utc','year','rate8','count'])
 table(out/'COVERAGE.csv',coverage,list(coverage[0]))
 save(out/'CALIBRATIONS.json',calibrations)
 save(out/'ATTEMPTS.json',attempts)
 protocol=dict(status='PASS_OWN_RASTER' if all(r['status']=='raster_verified_two_resolutions' for r in coverage) else 'PARTIAL_WITH_STOPS',documents=20,verified_documents=sum(r['status']=='raster_verified_two_resolutions' for r in coverage),frequency_rows=len(frequencies),
  first_stop=first,method='color-separated raster components with distance-transform deblending; PDF text anchors only; no vector paths',zooms=[3,5],
  historical_sources_only=True,PDF_or_raster_saved=False,model_evaluations=0,forecast_openings=0,author_outputs_read=False)
 save(out/'PROTOCOL.json',protocol)
 names=['SOURCE_LOCK.json','CODE_LOCK.json','FREQUENCIES.csv','COVERAGE.csv','CALIBRATIONS.json','ATTEMPTS.json','PROTOCOL.json']
 if first:names.append('FIRST_STOP.json')
 save(out/'FREEZE.json',dict(status='FROZEN_BEFORE_COMPARISON',files={n:sha((out/n).read_bytes()) for n in names}))
 print(json.dumps(protocol),flush=True)
if __name__=='__main__':main()
