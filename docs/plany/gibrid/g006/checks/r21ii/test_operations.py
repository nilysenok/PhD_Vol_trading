import unittest,hashlib,json
from copy import deepcopy
from operations import analyze,profile,SafeStop,WORDS
P='docs/plany/gibrid/kartochki/K1.md'
def source(text):
 raw=text.encode();rows=[];pos=0
 for n,line in enumerate(raw.splitlines(keepends=True),1):
  lower=line.decode().lower();rows.append(dict(path=P,line=n,start=pos,end=pos+len(line),sha256=hashlib.sha256(line).hexdigest(),mask=sum(1<<j for j,w in enumerate(WORDS) if w in lower)));pos+=len(line)
 return raw,rows
def run(text):
 raw,rows=source(text);return analyze(raw,P,hashlib.sha256(raw).hexdigest(),rows)
class Tests(unittest.TestCase):
 def test_unicode_bytes(self):
  text='α кириллица: log(x)';calls,s=run(text)
  self.assertEqual(calls[0]['start'],len('α кириллица: '.encode()));self.assertEqual(calls[0]['end']-calls[0]['start'],3)
 def test_literal_names(self):
  c,s=run('catalog(x) x.log(y) _log(z) Лlog(a) LOG(b) log (c) I\t(d)')
  self.assertEqual([x['op'] for x in c],['log','I'])
 def test_nested(self):
  c,s=run('exp(log(abs(x))) + sqrt(y)')
  self.assertEqual([x['depth'] for x in c],[0,1,2,0]);self.assertEqual(s['nested'],2)
 def test_nonaccepted_outer_not_counted(self):
  c,s=run('log( sqrt(x)')
  self.assertEqual([(x['op'],x['depth']) for x in c],[('sqrt',0)])
 def test_empty(self):
  c,s=run('log() exp( \t) sqrt(\t )')
  self.assertEqual(c,[]);self.assertEqual(s['eligible'],1);self.assertEqual(s['matched'],0)
 def test_missing_closing(self):
  self.assertEqual(run('sqrt(x')[0],[])
 def test_one_line_only(self):
  self.assertEqual(run('sqrt(\nx)')[0],[])
 def test_argument_not_exported(self):
  c,s=run('log(SECRET_ARGUMENT+987.654)')
  v=json.dumps([c,s]);self.assertNotIn('SECRET_ARGUMENT',v);self.assertNotIn('987.654',v)
 def test_outcome_bits(self):
  for token in ('результат','QLIKE','Full','2019','2022','проверка'):
   c,s=run(token+' log(x)');self.assertEqual(c,[]);self.assertEqual(s['eligible'],0)
 def test_denylist(self):
  for token in ('метрика','цель','эффект','ошибка','тест','2017','2018','2020','2021','2023','2024','2025','2026','http',':secure://'):
   c,s=run(token+' log(x)');self.assertEqual(c,[]);self.assertEqual(s['eligible'],0)
 def test_allowed_years_not_guessed(self):
  self.assertEqual(run('2014 2015 2016 log(x)')[1]['calls'],1)
 def test_case_sensitive(self):
  c,s=run('ln(x)+log1p(y)+expm1(z)+Ln(k)')
  self.assertEqual([x['op'] for x in c],['ln','log1p','expm1'])
 def test_crlf(self):
  c,s=run('log(x)\r\nexp(y)\r\n')
  self.assertEqual(c[1]['start'],len(b'log(x)\r\n'));self.assertEqual(s['eligible'],2)
 def test_quotes_not_interpreted(self):
  c,s=run("log(')')")
  self.assertEqual([x['op'] for x in c],['log'])
 def test_zero_document(self):
  c,s=run('');self.assertEqual(c,[]);self.assertEqual(s,dict(path=P,eligible=0,matched=0,calls=0,nested=0,ops=''))
 def test_summary_unique_order(self):
  c,s=run('sqrt(x)+log(x)+sqrt(y)+I(x)')
  self.assertEqual(s['ops'],'I|log|sqrt');self.assertEqual(s['matched'],1);self.assertEqual(s['calls'],4)
 def test_profile(self):
  ss=[dict(ops=x) for x in ('log|clip|mean','std','abs','')];p=profile(ss)
  self.assertEqual(p['group_document_counts'],[2,1,1]);self.assertEqual(p['intersection_masks']['7'],1);self.assertEqual(p['other_operation_documents'],1)
 def test_sha_and_coordinates_before_decode(self):
  raw=b'\xff';r=[dict(path=P,line=1,start=0,end=1,sha256=hashlib.sha256(raw).hexdigest(),mask=0)]
  with self.assertRaises(SafeStop) as e:analyze(raw,P,'0'*64,r)
  self.assertEqual(e.exception.kind,'document_sha')
  r[0]['start']=1
  with self.assertRaises(SafeStop) as e:analyze(raw,P,hashlib.sha256(raw).hexdigest(),r)
  self.assertEqual(e.exception.kind,'line_coordinates')
 def test_incomplete_coverage(self):
  raw,r=source('log(x)\nexp(y)')
  with self.assertRaises(SafeStop) as e:analyze(raw,P,hashlib.sha256(raw).hexdigest(),r[:1])
  self.assertEqual(e.exception.kind,'incomplete_coverage')
 def test_line_sha_mask_mismatch(self):
  for k,v,kind in [('sha256','0'*64,'line_sha'),('mask',0,'line_mask')]:
   raw,r=source('формула log(x)');r[0][k]=v
   with self.assertRaises(SafeStop) as e:analyze(raw,P,hashlib.sha256(raw).hexdigest(),r)
   self.assertEqual(e.exception.kind,kind)
if __name__=='__main__':unittest.main()
