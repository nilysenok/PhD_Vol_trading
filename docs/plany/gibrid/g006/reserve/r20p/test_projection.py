"""Artificial CSV only; no Git operations or source rows."""
import io,unittest
from projector import HEADER,project,line,ProjectionError
from roster import roster
from run import commit_type,ordinary_entry,SOURCE


def artificial(n='150',name='ARTIFICIAL',others=None):
    return line([n,name]+(['unused']*15 if others is None else others))


def extract(payload):
    out=io.BytesIO();project(io.BytesIO(payload),out);return out.getvalue()


class ProjectionTests(unittest.TestCase):
    def test_selected_commas_quotes(self):
        self.assertEqual(extract(HEADER+artificial(name='a,"b"')),b'n,pravilo\n150,"a,""b"""\n')
    def test_multiline_selected(self):
        name='ART\nIFICIAL\rNAME'
        canonical,_=roster(extract(HEADER+artificial(name=name)),strict=False)
        self.assertEqual(canonical,b'ordinal,n,pravilo\n'+line([0,150,name]))
    def test_ignored_multiline(self):
        others=['unused,with\nlines','"quoted"','CR\rLF']+['other']*12
        self.assertEqual(extract(HEADER+artificial(others=others)),extract(HEADER+artificial()))
    def test_other_bytes_not_decoded(self):
        source=HEADER+b'150,ART,'+b'\xff,'*14+b'\xff\n'
        self.assertEqual(extract(source),b'n,pravilo\n150,ART\n')
    def test_swapped_header(self):
        with self.assertRaises(ProjectionError):extract(HEADER.replace(b'n,pravilo',b'pravilo,n')+artificial())
    def test_header_stop_before_data(self):
        source=io.BytesIO(b'bad\nNEVER READ');out=io.BytesIO()
        with self.assertRaises(ProjectionError):project(source,out)
        self.assertEqual(source.tell(),4)
    def test_column_count(self):
        with self.assertRaises(ProjectionError):extract(HEADER+line(['150','ART']+['other']*14))
    def test_unclosed_quote(self):
        with self.assertRaises(ProjectionError):extract(HEADER+b'150,"ART')
    def test_quote_in_plain(self):
        with self.assertRaises(ProjectionError):extract(HEADER+b'150,AR"T,'+b'x,'*14+b'x\n')
    def test_after_quote(self):
        with self.assertRaises(ProjectionError):extract(HEADER+b'150,"ART"x,'+b'x,'*14+b'x\n')
    def test_no_final_lf(self):
        self.assertEqual(extract(HEADER+artificial()[:-1]),extract(HEADER+artificial()))
    def test_crlf_records(self):
        self.assertEqual(extract(HEADER+artificial()[:-1]+b'\r\n'),extract(HEADER+artificial()))
    def test_empty_name(self):
        with self.assertRaises(ProjectionError):roster(extract(HEADER+artificial(name='')),False)
    def test_range(self):
        with self.assertRaises(ProjectionError):roster(extract(HEADER+artificial(n='501')),False)
    def test_n_type(self):
        with self.assertRaises(ProjectionError):roster(extract(HEADER+artificial(n='150.0')),False)
    def test_duplicates_order(self):
        data=HEADER+artificial(name='B')+artificial(name='A')+artificial(name='B')
        canonical,counts=roster(extract(data),False)
        self.assertEqual(canonical,b'ordinal,n,pravilo\n0,150,B\n1,150,A\n')
        self.assertEqual(counts['duplicate_pairs'],1)
    def test_full_artificial_coverage(self):
        data=HEADER+b''.join(artificial(str(n),'ART_'+name) for n in range(150,501) for name in ('Z','X','Y'))
        _,counts=roster(extract(data))
        self.assertEqual(counts['unique_pairs'],1053)
    def test_coverage_failure(self):
        with self.assertRaises(ProjectionError):roster(extract(HEADER+artificial()))
    def test_error_no_content(self):
        secret=b'NOT_A_REAL_SOURCE_VALUE'
        try:extract(HEADER+b'150,ART,'+secret+b'"\n')
        except ProjectionError as e:self.assertNotIn(secret.decode(),str(e))
        else:self.fail('malformed structure accepted')
    def test_commit_type(self):
        commit_type(b'commit\n')
        with self.assertRaises(ProjectionError):commit_type(b'tag\n')
    def test_git_regular(self):
        value=b'100644 blob '+b'a'*40+b'\t'+SOURCE.encode()+b'\0'
        self.assertEqual(ordinary_entry(value),('a'*40,'100644'))
        for mode in (b'120000',b'160000',b'040000'):
            with self.assertRaises(ProjectionError):ordinary_entry(value.replace(b'100644',mode))


if __name__=='__main__':unittest.main()
