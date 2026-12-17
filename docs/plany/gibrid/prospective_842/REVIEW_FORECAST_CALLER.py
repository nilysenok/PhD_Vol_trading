"""Independent fake-only842 caller/certificate checks; no actual source/fit read."""
import copy,json,tempfile,pathlib
from unittest.mock import patch
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import run842_forecast as r
from models_v2.gl3v.gibrid.dynamic_joint_a.adapter842.keys import schedule,day
p=dict(theta=[0.]*222,gradient=[0.]*222,J=-1.,passed=True,status='CONVERGED',original_certificate_equal=True,gradient_criterion_met=True,free_gradient_inf=0.)
b=dict(status='COMPLETED',passed=True,diagonal=copy.deepcopy(p),full=copy.deepcopy(p),selected='DIAGONAL',selected_theta=[0.]*222)
with tempfile.TemporaryDirectory() as td:
 root=pathlib.Path(td);(root/'fits/fits').mkdir(parents=True);(root/'card').write_text('FAKE CARD')
 scopes=[]
 for n,scope in enumerate(sorted({(v['tag'],v['block'],str(v['cut'])) for v in schedule().values()})):
  tag,block,cut=scope;key=f'{n:064x}';fitpath=root/'fits/fits'/(key+'.json')
  fit=dict(prefix_key=key,prefix=dict(cut=day(np.datetime64(cut)),past_digest='d'*64,status='READY'),result=copy.deepcopy(b),config_sha256='c'*64,code_digest='e'*64,source_endpoints=dict(full='2016-12-31',T2019='2018-12-31'))
  fitpath.write_text(json.dumps(fit));scopes.append(dict(tag=tag,block=block,prefix_key=key,fit=dict(path='fits/'+key+'.json',sha256=r.digest(fitpath),status='CONVERGED')))
 receipt=dict(completed=True,scopes=scopes,delivery_keys=54,config_sha256='c'*64,code_digest='e'*64)
 rp=root/'fits/FIT_RECEIPT.json';rp.write_text(json.dumps(receipt))
 cfg=dict(fit_root='fits',card_path='card',card_sha256=r.digest(root/'card'),runtime_sha256={},tail=dict(absolute_tolerance=1e-13,relative_tolerance=1e-13,max_days=10000),source_endpoints=dict(full='2016-12-31',T2019='2018-12-31'),output='output')
 cp=root/'CONFIG.json';cp.write_text(json.dumps(cfg))
 with patch.object(r,'REPO',root),patch.object(r,'CONFIG',cp),patch.object(r,'frozen',lambda path:None):
  r.preflight()
  last=root/'fits'/scopes[-1]['fit']['path'];bad=json.loads(last.read_text());bad['result']['full']['gradient'][0]=1e-5;last.write_text(json.dumps(bad));scopes[-1]['fit']['sha256']=r.digest(last);rp.write_text(json.dumps(receipt))
  try:r.preflight()
  except ValueError as e:print('PASS fake last-of18 bad original gradient rejected before run/source/output:',str(e))
  else:raise AssertionError('MISSING_ALL18_ENDPOINT_PREFLIGHT')
print('PASS independent complete18 fake manifest/last endpoint negative; actual bytes0')
with patch.object(r,'preflight',side_effect=AssertionError('EARLY_METADATA')):
 try:r.run(False)
 except PermissionError:pass
 else:raise AssertionError('DEFAULT_DENY')
r.endpoint_certificate(b)
changes=[lambda x:x['full']['gradient'].__setitem__(0,1e-5),lambda x:x['diagonal']['theta'].__setitem__(17,1.),lambda x:x['full'].__setitem__('passed',False),lambda x:x['full'].__setitem__('status','MAXITER'),lambda x:x['full'].__setitem__('original_certificate_equal',False),lambda x:x.__setitem__('selected','FULL'),lambda x:x['full'].__setitem__('J',float('nan')),lambda x:x.__setitem__('passed',False),lambda x:x['full'].__setitem__('theta',[0.]*221),lambda x:x['full']['gradient'].__setitem__(1,float('inf'))]
for change in changes:
 bad=copy.deepcopy(b);change(bad)
 try:r.endpoint_certificate(bad)
 except ValueError:pass
 else:raise AssertionError('BAD_ENDPOINT')
print('PASS independent defaultdeny beforemetadata +10 endpoint/certificate negatives; actual source/fits0')
