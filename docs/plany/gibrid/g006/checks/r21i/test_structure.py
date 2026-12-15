import unittest,json,hashlib
from structure import index,IndexErrorSafe,WORDS
P='docs/plany/gibrid/kartochki/K1.md'
def run(raw):return index(raw,P,hashlib.sha256(raw).hexdigest())
class Tests(unittest.TestCase):
 def test_unicode_boundaries(self):
  raw='αβ\nформула\nпоследняя'.encode();rows=run(raw)
  self.assertEqual(len(rows),3);self.assertEqual(rows[1]['start'],len('αβ\n'.encode()))
  self.assertEqual(rows[-1]['end'],len(raw))
  for r in rows:self.assertEqual(r['sha256'],hashlib.sha256(raw[r['start']:r['end']]).hexdigest())
 def test_crlf_exact(self):
  a=run(b'a\r\nb\r\n');b=run(b'a\nb\n')
  self.assertEqual([(r['start'],r['end']) for r in a],[(0,3),(3,6)])
  self.assertNotEqual(a[0]['sha256'],b[0]['sha256'])
 def test_only_lf_splits(self):
  self.assertEqual(len(run(b'a\rb\vc')),1)
 def test_empty_and_blank(self):
  self.assertEqual(run(b''),[])
  self.assertEqual([x['element_type'] for x in run(b'\n \n')],['blank','blank'])
  self.assertEqual([x['mask'] for x in run(b'\n \n')],[0,0])
 def test_no_extra_trailing_line(self):
  self.assertEqual(len(run(b'a\n')),1);self.assertEqual(len(run(b'a')),1)
 def test_all_word_bits(self):
  rows=run('|'.join(WORDS).encode())
  self.assertEqual(rows[0]['mask'],(1<<len(WORDS))-1)
 def test_case_and_sigma(self):
  a=run('Σ'.encode())[0]['mask'];b=run('σ'.encode())[0]['mask']
  self.assertEqual(a,b);self.assertEqual(a,1<<WORDS.index('σ'))
 def test_no_normalization(self):
  a=run('при\t'.encode())[0]['mask'];b=run('при '.encode())[0]['mask']
  self.assertEqual(a,0);self.assertEqual(b,1<<WORDS.index('при '))
 def test_mask_mixed_results(self):
  r=run('формула QLIKE результат FULL 2019'.encode())[0]
  for token in ('формул','qlike','результат','full','2019'):self.assertTrue(r['mask']&(1<<WORDS.index(token)))
 def test_markers_never_exported(self):
  raw='# SECRET_HEADING\n1. SECRET_TOKEN 123.456\nРезультат 0.000123 SECRET_OUTCOME\n'.encode()
  out=json.dumps(run(raw),ensure_ascii=False)
  for token in ('SECRET','123.456','0.000123','Результат'):self.assertNotIn(token,out)
 def test_types_only(self):
  r=run(b'# secret\n  ## more\n1. item\n- bullet\n```x\nplain\n')
  self.assertEqual([x['element_type'] for x in r],['heading','heading','numbered_item','bullet_item','fence','plain'])
  self.assertEqual(r[1]['heading_level'],2);self.assertEqual(r[2]['item_number'],1)
 def test_sha_before_decoding(self):
  with self.assertRaises(IndexErrorSafe) as e:index(b'\xff',P,'0'*64)
  self.assertEqual(e.exception.kind,'sha_mismatch')
 def test_bad_utf8_sanitized(self):
  raw=b'SECRET\xff'
  with self.assertRaises(IndexErrorSafe) as e:run(raw)
  self.assertEqual(e.exception.kind,'invalid_utf8');self.assertNotIn('SECRET',str(e.exception))
 def test_output_schema(self):
  self.assertEqual(set(run(b'x')[0]),{'path','line','start','end','sha256','mask','element_type','heading_level','item_number'})
if __name__=='__main__':unittest.main()
