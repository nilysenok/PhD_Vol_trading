"""Reuse the frozen announcement schedule after the mandatory START only."""
from unittest.mock import patch
import sys
import s3fraction as stages
import payout100

s = stages.s


def setup(stack):
    stages.setup(stack)
    stack.enter_context(patch.object(s.r,'grid',payout100.grid))


if __name__=='__main__':
    s.main(int(sys.argv[1]),sys.argv[2],setup)
