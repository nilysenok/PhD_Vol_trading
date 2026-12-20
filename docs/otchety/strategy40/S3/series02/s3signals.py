"""Common full-grid plan with explicit signal paths for each variant and control."""
import sys
import s3stage as s
import phase
from s3hold import signals
from unittest.mock import patch


def setup(stack):
    stack.enter_context(patch.object(s.series,'signals',signals))
    stack.enter_context(patch.object(s.series,'decompose',phase.decompose))
    stack.enter_context(patch.object(s.r,'book',s.book70))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
