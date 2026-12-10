"""Synthetic only: G73 root cause, no market files read."""
import sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / 'scripts' / 'trend'))
import cel_metr as M
import cel_sel12 as S12
import cel_sel18 as S18

pt = SimpleNamespace(o=lambda key: 1, wm='Nu')
old_scale = S18.scale18(pt)
position = S12.hold_weight(np.ones(32), pt.wm, 1)
assert np.all(position == 17)
P = np.zeros((32,17)); P[:,0] = position
G = np.zeros_like(P); G[1,0] = -1.7
Z = np.zeros_like(P)
present = np.zeros_like(P, dtype=bool); present[:,0] = True
w = M.Wide(np.arange('2020-01-01','2020-02-02',dtype='datetime64[D]'),P,G,Z,Z,None,present,old_scale)
rows = np.ones(32,dtype=bool)
old = float(M.ticker_rows(w,rows,['X']).iloc[0].max_dd_pct)
w.scale = 17
correct = float(M.ticker_rows(w,rows,['X']).iloc[0].max_dd_pct)
assert old == 20.0 and correct == 10.0, (old,correct)
assert old == 2*correct
print(f'position=17 old_scale={old_scale} correct_scale=17 old_dd={old}% correct_dd={correct}%')
