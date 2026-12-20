"""Python 3.9 compatibility for the signed extra3 report. No market input."""
from unittest.mock import patch
import sys
import extra3


def equal_zip(a,b,strict):
    assert strict and len(a)==len(b)
    return zip(a,b)


if __name__=='__main__':
    with patch.object(extra3,'zip',equal_zip,create=True):
        extra3.difference(int(sys.argv[1]),sys.argv[2])
