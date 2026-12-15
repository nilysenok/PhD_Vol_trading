"""Artificial metadata and strings only, never repository documents."""
from pathlib import Path
import gzip,hashlib,json,subprocess,sys,unittest
from tempfile import TemporaryDirectory
from worker import WORDS,DENIED,OPS,GROUPS,extract,Stop
from run import validate,Stop as ValidationStop


def config(raw):
    result=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),lines=[])
    start=0
    while start<len(raw):
        found=raw.find(b'\n',start);end=found+1 if found>=0 else len(raw)
        piece=raw[start:end];lower=piece.decode('utf-8').lower()
        mask=sum(1<<j for j,word in enumerate(WORDS) if word in lower)
        result['lines'].append([len(result['lines'])+1,start,end,hashlib.sha256(piece).hexdigest(),mask])
        start=end
    return result


def own(text):
    raw=text.encode();c=config(raw);value=extract(raw,c);validate(value,c);return value


class OperationTests(unittest.TestCase):
    def test_exact_unicode_offsets(self):
        text='кир exp(β+1)\n';value=own(text);row=value['calls'][0]
        self.assertEqual(row,[1,len('кир '.encode()),len('кир exp'.encode()),'exp',0])
    def test_negative_lookbehind(self):
        value=own('mylog(x) np.log(x) яlog(x) _log(x) log(x)\n')
        self.assertEqual([r[3] for r in value['calls']],['log'])
    def test_case_sensitive(self):
        value=own('LOG(x) EXP(x) i(x) I(x) ln(x)\n')
        self.assertEqual([r[3] for r in value['calls']],['I','ln'])
    def test_nested(self):
        value=own('exp(log(clip(x,a,b)))\n')
        self.assertEqual([(r[3],r[4]) for r in value['calls']],[('exp',0),('log',1),('clip',2)])
        self.assertEqual(value['summary']['nested'],2)
    def test_empty(self):
        self.assertEqual(own('exp() log( ) ln(\t)\n')['calls'],[])
    def test_outer_empty_inner(self):
        value=own('exp(log())\n')
        self.assertEqual([(r[3],r[4]) for r in value['calls']],[('exp',0)])
    def test_unmatched_outer(self):
        value=own('exp(log(x)\n')
        self.assertEqual([(r[3],r[4]) for r in value['calls']],[('log',0)])
    def test_unmatched_all(self):self.assertEqual(own('exp(log(x\n')['calls'],[])
    def test_no_quote_interpretation(self):
        value=own('exp(")")\n')
        self.assertEqual([r[3] for r in value['calls']],['exp'])
    def test_no_cross_line_closing(self):
        value=own('exp(\nx)\n');self.assertEqual(value['calls'],[])
    def test_each_denied_substring(self):
        for word in DENIED:
            value=own(word.upper()+' exp(x)\n')
            self.assertEqual(value['summary']['eligible'],0)
    def test_high_bits(self):
        for word in WORDS[39:]:
            value=own(word+' exp(x)\n');self.assertEqual(value['summary']['eligible'],0)
    def test_allowed_year_is_not_emitted(self):
        value=own('exp(2015+123.4567+PRIVATE_ARGUMENT)\n')
        encoded=json.dumps(value)
        self.assertEqual(value['summary']['eligible'],1)
        self.assertNotIn('123.4567',encoded)
        self.assertNotIn('PRIVATE_ARGUMENT',encoded)
    def test_all_ops(self):
        value=own(' '.join(op+'(x)' for op in OPS)+'\n')
        self.assertEqual([r[3] for r in value['calls']],list(OPS))
        self.assertEqual(value['summary']['ops'],'|'.join(sorted(OPS)))
    def test_groups_and_others(self):
        self.assertEqual(set(OPS)-set.union(*GROUPS),set(('sign','std','var','cov','corr')))
    def test_crlf_and_last_fragment(self):
        value=own('exp(x)\r\nкир ln(x)')
        self.assertEqual(len(value['calls']),2)
        self.assertEqual(value['calls'][1][1],len('exp(x)\r\nкир '.encode()))
    def test_empty_line_eligible(self):
        value=own('\n')
        self.assertEqual(value['summary'],dict(eligible=1,matched=0,calls=0,nested=0,ops=''))
    def test_sha_before_decoding(self):
        c=dict(sha256='0'*64,bytes=1,lines=[])
        with self.assertRaises(Stop) as err:extract(b'\xff',c)
        self.assertEqual(err.exception.kind,'DocumentIdentity')
    def test_line_sha_before_decoding(self):
        raw=b'\xff';c=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=1,lines=[[1,0,1,'0'*64,0]])
        with self.assertRaises(Stop) as err:extract(raw,c)
        self.assertEqual(err.exception.kind,'LineSHA')
    def test_line_boundary(self):
        raw=b'exp(x)\n';c=config(raw);c['lines'][0][2]-=1
        with self.assertRaises(Stop):extract(raw,c)
    def test_mask_mismatch(self):
        raw=b'exp(x)';c=config(raw);c['lines'][0][4]=1
        with self.assertRaises(Stop) as err:extract(raw,c)
        self.assertEqual(err.exception.kind,'LineMask')
    def test_validator_rejects_text(self):
        raw=b'exp(x)';c=config(raw);value=extract(raw,c);value['raw']='PRIVATE'
        with self.assertRaises(ValidationStop):validate(value,c)
    def test_worker_no_tokens(self):
        raw=b'exp(PRIVATE_ARGUMENT+123.4567)\nPRIVATE_PROSE\n'
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path=Path(tmp)/'synthetic.json.gz'
            with gzip.open(path,'wt') as f:json.dump({'synthetic':config(raw)},f)
            r=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('worker.py')),str(path),'synthetic'],
                             input=raw,capture_output=True)
        self.assertEqual(r.returncode,0);self.assertEqual(r.stderr,b'')
        for marker in (b'PRIVATE_ARGUMENT',b'PRIVATE_PROSE',b'123.4567'):
            self.assertNotIn(marker,r.stdout)
    def test_strict_utf8_without_context(self):
        raw=b'\xff';c=dict(sha256=hashlib.sha256(raw).hexdigest(),bytes=1,
                            lines=[[1,0,1,hashlib.sha256(raw).hexdigest(),0]])
        with self.assertRaises(Stop) as err:extract(raw,c)
        self.assertEqual(err.exception.kind,'StrictUTF8')


if __name__=='__main__':unittest.main()
