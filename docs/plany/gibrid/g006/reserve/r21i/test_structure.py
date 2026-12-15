"""Artificial UTF8/CRLF and control markers only, never repository documents."""
from pathlib import Path
import hashlib,json,subprocess,sys,unittest
from worker import WORDS,index,Stop
from run import validate,Stop as ValidationStop


def own(raw):return index(raw,hashlib.sha256(raw).hexdigest())


class StructureTests(unittest.TestCase):
    def test_unicode_byte_offsets(self):
        a='# НЕРАЗГЛАШАЕМЫЙ_ЗАГОЛОВОК\r\n'.encode();b='1. Формула β=θ\n'.encode()
        result=own(a+b)
        self.assertEqual(result['lines'][0][1:3],[0,len(a)])
        self.assertEqual(result['lines'][1][1:3],[len(a),len(a+b)])
        self.assertEqual(result['lines'][0][3],hashlib.sha256(a).hexdigest())
    def test_crlf_not_normalized(self):
        a=own(b'x\n');b=own(b'x\r\n')
        self.assertNotEqual(a['sha256'],b['sha256'])
        self.assertNotEqual(a['lines'][0][3],b['lines'][0][3])
    def test_lf_only_splitting(self):
        result=own('слово\rдругое\u2028третье\nконец'.encode())
        self.assertEqual(len(result['lines']),2)
    def test_last_without_lf(self):
        raw='последняя'.encode();result=own(raw)
        self.assertEqual(result['lines'][0][1:3],[0,len(raw)])
    def test_empty_lines(self):
        result=own(b'\n\n');self.assertEqual(len(result['lines']),2)
        self.assertEqual([r[4] for r in result['lines']],[0,0])
    def test_empty_document(self):
        result=own(b'');self.assertEqual(result['lines'],[])
        validate(result,hashlib.sha256(b'').hexdigest(),0)
    def test_lower_only(self):
        a=own('ФОРМУЛА Σ β QLIKE'.encode())['mask_or']
        b=own('формула σ β qlike'.encode())['mask_or']
        self.assertEqual(a,b);self.assertTrue(a & (1<<WORDS.index('σ')))
    def test_dictionary_order(self):
        for i,word in enumerate(WORDS):
            self.assertTrue(own(word.encode())['mask_or'] & (1<<i))
    def test_trailing_space_is_meaningful(self):
        bit=1<<WORDS.index('при ')
        self.assertFalse(own('при\t'.encode())['mask_or'] & bit)
        self.assertTrue(own('при '.encode())['mask_or'] & bit)
    def test_sha_before_decoding(self):
        with self.assertRaises(Stop) as err:index(b'\xff','0'*64)
        self.assertEqual(str(err.exception),'DocumentSHA')
    def test_strict_utf8(self):
        with self.assertRaises(Stop) as err:own(b'\xff')
        self.assertEqual(str(err.exception),'StrictUTF8')
    def test_lexical_elements_only(self):
        raw=b'# hidden\n  ## secret\n1. hidden\n27) secret\n1.25 parameter\n'
        result=own(raw)
        self.assertEqual([(r[0],r[1]) for r in result['elements']],
                         [('heading',1),('heading',2),('point',1),('point',27)])
    def test_no_titles_words_values(self):
        raw=b'# PRIVATE_TITLE_MARKER\n1. result PRIVATE_OUTCOME_MARKER 123.4567\n'
        encoded=json.dumps(own(raw)).encode()
        for marker in (b'PRIVATE_TITLE_MARKER',b'PRIVATE_OUTCOME_MARKER',b'123.4567'):
            self.assertNotIn(marker,encoded)
    def test_worker_boundary(self):
        raw=b'# NEVER_EXPOSE_THIS\n1. 0.123456789 NEVER_EXPOSE_RESULTS\n'
        worker=Path(__file__).with_name('worker.py')
        r=subprocess.run([sys.executable,'-B',str(worker),hashlib.sha256(raw).hexdigest()],
                         input=raw,capture_output=True)
        self.assertEqual(r.returncode,0);self.assertEqual(r.stderr,b'')
        self.assertNotIn(b'NEVER_EXPOSE',r.stdout);self.assertNotIn(b'0.123456789',r.stdout)
        validate(json.loads(r.stdout),hashlib.sha256(raw).hexdigest(),len(raw))
    def test_worker_error_no_context(self):
        worker=Path(__file__).with_name('worker.py');raw=b'\xffPRIVATE_MARKER'
        r=subprocess.run([sys.executable,'-B',str(worker),hashlib.sha256(raw).hexdigest()],
                         input=raw,capture_output=True)
        self.assertEqual(r.returncode,1);self.assertEqual(r.stdout,b'')
        self.assertEqual(r.stderr,b'StrictUTF8\n')
    def test_validator_rejects_text(self):
        raw=b'artificial';value=own(raw);value['raw']='PRIVATE_MARKER'
        with self.assertRaises(ValidationStop):validate(value,hashlib.sha256(raw).hexdigest(),len(raw))
    def test_validator_bounds(self):
        raw=b'artificial';value=own(raw);value['lines'][0][2]+=1
        with self.assertRaises(ValidationStop):validate(value,hashlib.sha256(raw).hexdigest(),len(raw))
    def test_validator_mask(self):
        raw=b'artificial';value=own(raw);value['lines'][0][4]=1<<len(WORDS)
        with self.assertRaises(ValidationStop):validate(value,hashlib.sha256(raw).hexdigest(),len(raw))


if __name__=='__main__':unittest.main()
