import csv,io,unittest
from projector import HEADER,ProjectionError,pairs,collect,canonical


def parse(blob,full=False):
    source=io.BytesIO(blob)
    return collect(pairs(lambda:source.read(1)),full)


def row(n='150',name='P5',others=None):
    values=[n,name]+(['ignored']*15 if others is None else others)
    f=io.StringIO(newline='');csv.writer(f,lineterminator='\n').writerow(values)
    return f.getvalue().encode('utf-8')

class ProjectorTests(unittest.TestCase):
    def test_complete_artificial_universe(self):
        blob=HEADER+b''.join(row(str(n),p)for n in range(150,501)for p in ('a','b','c'))
        u,d,r=parse(blob,True);self.assertEqual((len(u),d,r),(1053,0,1053));self.assertEqual(u[0],(150,'a'));self.assertEqual(u[-1],(500,'c'))
    def test_stable_first_occurrence(self):
        u,d,r=parse(HEADER+row('151','z')+row('150','b')+row('151','z'));self.assertEqual(u,[(151,'z'),(150,'b')]);self.assertEqual((d,r),(1,3))
    def test_selected_quotes_comma_newline_unicode(self):
        name='α,"x"\nline';u,_,_=parse(HEADER+row(name=name));self.assertEqual(u,[(150,name)])
    def test_ignored_quoted_newlines(self):
        ignored=['private,\n"quoted"\r\nvalue']*15
        u,_,_=parse(HEADER+row(others=ignored));self.assertEqual(u,[(150,'P5')])
    def test_ignored_non_utf8_not_interpreted(self):
        blob=HEADER+b'150,P5,'+b','.join([b'\xff\xfePOISON']*15)+b'\n';self.assertEqual(parse(blob)[0],[(150,'P5')])
    def test_no_normalization_of_name(self):self.assertEqual(parse(HEADER+row(name=' P5 '))[0],[(150,' P5 ')])
    def test_permuted_header_rejected_before_body(self):
        blob=HEADER.replace(b'n,pravilo,',b'pravilo,n,')+row()
        with self.assertRaises(ProjectionError)as e:parse(blob)
        self.assertEqual((e.exception.kind,e.exception.record),('HeaderMismatch',0))
    def test_header_stops_before_body_when_mismatch(self):
        source=io.BytesIO(b'bad\nDO_NOT_READ')
        with self.assertRaises(ProjectionError):list(pairs(lambda:source.read(1)))
        self.assertEqual(source.tell(),4)
    def test_empty_name(self):
        with self.assertRaises(ProjectionError)as e:parse(HEADER+row(name=''))
        self.assertEqual(e.exception.kind,'EmptyName')
    def test_out_of_range(self):
        for n in ('149','501','150.0','+150',' 150'):
            with self.assertRaises(ProjectionError):parse(HEADER+row(n))
    def test_wrong_column_count(self):
        for blob in (b'150,P5\n',b'150,P5,'+b','.join([b'x']*16)+b'\n'):
            with self.assertRaises(ProjectionError):parse(HEADER+blob)
    def test_broken_quotes(self):
        for tail in (b'150,"P5',b'150,"P5"bad,'+b'x,'*14+b'x\n',b'150,P"5,'+b'x,'*14+b'x\n'):
            with self.assertRaises(ProjectionError):parse(HEADER+tail)
    def test_lf_crlf_and_eof(self):
        for tail in (row(),row().replace(b'\n',b'\r\n'),row()[:-1]):self.assertEqual(parse(HEADER+tail)[0],[(150,'P5')])
    def test_invalid_selected_encoding(self):
        with self.assertRaises(ProjectionError):parse(HEADER+b'150,\xff,'+b'x,'*14+b'x\n')
    def test_record_error_sanitized(self):
        with self.assertRaises(ProjectionError)as e:parse(HEADER+row()+row(name=''))
        self.assertEqual((e.exception.kind,e.exception.record),('EmptyName',2));self.assertNotIn('ignored',str(e.exception))
    def test_canonical_minimal_output(self):
        self.assertEqual(canonical([(150,'a'),(151,'a,b')]),b'ordinal,n,pravilo\n0,150,a\n1,151,"a,b"\n')
    def test_coverage_fails_without_subset_escape(self):
        with self.assertRaises(ProjectionError)as e:parse(HEADER+row(),True)
        self.assertEqual(e.exception.kind,'RosterCoverage')

if __name__=='__main__':unittest.main()
