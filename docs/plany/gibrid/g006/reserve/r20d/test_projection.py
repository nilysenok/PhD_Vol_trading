"""Artificial CSV only; no Git or source access."""
import io,unittest
from projector import HEADER,FIELDS,line,project,Stop
from metadata import parse_projection

PATH='docs/plany/gibrid/kartochki/K1_SYNTHETIC.md'


def artificial(n='150',name='ART',card=PATH,sha='a'*64,amendment='',amend_sha='',other='IGNORED'):
    values=[other]*17
    for i,v in zip((0,1,11,12,13,14),(n,name,card,sha,amendment,amend_sha)):values[i]=v
    return line(values)


def extract(payload):
    sink=io.BytesIO();project(io.BytesIO(payload),sink);return sink.getvalue()


def expected(names=('ART',)):
    return b'ordinal,n,pravilo\n'+b''.join(line((i,150,name)) for i,name in enumerate(names))


class ProjectionTests(unittest.TestCase):
    def test_six_positions(self):
        value=extract(HEADER+artificial())
        self.assertEqual(value,line(FIELDS)+line(('150','ART',PATH,'a'*64,'','')))
    def test_quotes_multiline(self):
        name='ART,"line\nnext\r"'
        data=extract(HEADER+artificial(name=name,other='IGNORED,with\nquotes"'))
        rows,_=parse_projection(data,expected((name,)),strict=False)
        self.assertEqual(rows[0]['pravilo'],name)
    def test_ignored_values_independent(self):
        a=extract(HEADER+artificial(other='PRIVATE_MARKER_NOT_WHITELISTED'))
        b=extract(HEADER+artificial(other='OTHER\n,QUOTED"'))
        self.assertEqual(a,b);self.assertNotIn(b'PRIVATE_MARKER',a)
    def test_ignored_not_decoded(self):
        values=[b'\xff']*17
        for i,v in zip((0,1,11,12,13,14),(b'150',b'ART',PATH.encode(),b'a'*64,b'',b'')):values[i]=v
        self.assertEqual(extract(HEADER+b','.join(values)+b'\n'),extract(HEADER+artificial()))
    def test_header_swap(self):
        with self.assertRaises(Stop):extract(HEADER.replace(b'n,pravilo',b'pravilo,n')+artificial())
    def test_header_stops_before_rows(self):
        source=io.BytesIO(b'bad\nNEVER READ')
        with self.assertRaises(Stop):project(source,io.BytesIO())
        self.assertEqual(source.tell(),4)
    def test_empty_name(self):
        with self.assertRaises(Stop):parse_projection(extract(HEADER+artificial(name='')),expected(),strict=False)
    def test_range(self):
        with self.assertRaises(Stop):parse_projection(extract(HEADER+artificial(n='501')),expected(),strict=False)
    def test_integer_type(self):
        with self.assertRaises(Stop):parse_projection(extract(HEADER+artificial(n='150.0')),expected(),strict=False)
    def test_identical_duplicate(self):
        rows,duplicates=parse_projection(extract(HEADER+artificial()*2),expected(),1,False)
        self.assertEqual((len(rows),duplicates),(1,1))
    def test_duplicate_reference_conflict(self):
        with self.assertRaises(Stop) as err:
            parse_projection(extract(HEADER+artificial()+artificial(sha='b'*64)),expected(),1,False)
        self.assertEqual(err.exception.kind,'InconsistentDuplicateReference')
    def test_order_mismatch(self):
        with self.assertRaises(Stop):
            parse_projection(extract(HEADER+artificial(name='B')+artificial(name='A')),expected(('A','B')),strict=False)
    def test_duplicate_count(self):
        with self.assertRaises(Stop):parse_projection(extract(HEADER+artificial()*2),expected(),strict=False)
    def test_full_artificial_coverage(self):
        payload=HEADER+b''.join(artificial(str(n),'ART_'+name) for n in range(150,501) for name in ('Z','X','Y'))
        wanted=b'ordinal,n,pravilo\n'+b''.join(line((3*(n-150)+i,n,'ART_'+name))
                                              for n in range(150,501) for i,name in enumerate(('Z','X','Y')))
        rows,_=parse_projection(extract(payload),wanted)
        self.assertEqual(len(rows),1053)
    def test_bad_columns(self):
        with self.assertRaises(Stop):extract(HEADER+line(['150','ART']))
    def test_unclosed_quote(self):
        with self.assertRaises(Stop):extract(HEADER+b'150,"ART')
    def test_bad_quote(self):
        with self.assertRaises(Stop):extract(HEADER+b'150,AR"T,'+b'x,'*14+b'x\n')
    def test_bad_after_quote(self):
        with self.assertRaises(Stop):extract(HEADER+b'150,"ART"x,'+b'x,'*14+b'x\n')
    def test_final_record_no_lf(self):
        self.assertEqual(extract(HEADER+artificial()[:-1]),extract(HEADER+artificial()))
    def test_record_crlf(self):
        self.assertEqual(extract(HEADER+artificial()[:-1]+b'\r\n'),extract(HEADER+artificial()))
    def test_safe_error(self):
        try:extract(HEADER+b'150,ART,DO_NOT_LOG_THIS"\n')
        except Stop as e:self.assertNotIn('DO_NOT_LOG',str(e))
        else:self.fail('bad structure accepted')


if __name__=='__main__':unittest.main()
