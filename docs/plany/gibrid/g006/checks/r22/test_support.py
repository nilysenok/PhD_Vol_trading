import json
from datetime import date, timedelta
from fractions import Fraction as F
from pathlib import Path
import unittest
import numpy as np
from mpmath import iv
import exact
import intervals as num
import state
import fit
import policies


def prices():
    return ([F(i + 2, 1000) for i in range(17)],
            [F(i + 3, 900) for i in range(17)],
            [F((i % 5) + 2, 700) for i in range(17)])


def build_z(values):
    return lambda ctx: [num.interval(v) for v in values]


