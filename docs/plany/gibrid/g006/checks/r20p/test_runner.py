import unittest
from runner import metadata,COMMIT,SOURCE
from projector import ProjectionError


def entry(mode=b'100644',kind=b'blob',path=None):return mode+b' '+kind+b' '+b'0'*40+b'\t'+(path or SOURCE.encode())+b'\0'

class MetadataTests(unittest.TestCase):
    def test_ordinary_file(self):
        for mode in (b'100644',b'100755'):self.assertEqual(metadata(b'commit\n',COMMIT.encode()+b'\n',entry(mode)),mode.decode())
    def test_not_commit(self):
        with self.assertRaises(ProjectionError):metadata(b'blob\n',COMMIT.encode()+b'\n',entry())
    def test_commit_mismatch(self):
        with self.assertRaises(ProjectionError):metadata(b'commit\n',b'0'*40+b'\n',entry())
    def test_symlink_tree_rejected(self):
        for mode,kind in [(b'120000',b'blob'),(b'040000',b'tree')]:
            with self.assertRaises(ProjectionError):metadata(b'commit\n',COMMIT.encode()+b'\n',entry(mode,kind))
    def test_other_path_rejected(self):
        with self.assertRaises(ProjectionError):metadata(b'commit\n',COMMIT.encode()+b'\n',entry(path=b'other.csv'))
    def test_extra_entry_rejected(self):
        with self.assertRaises(ProjectionError):metadata(b'commit\n',COMMIT.encode()+b'\n',entry()+entry())

if __name__=='__main__':unittest.main()
