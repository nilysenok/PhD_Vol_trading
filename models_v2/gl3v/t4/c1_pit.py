"""Цикл 1 гибрида: проверка «будущее не меняет прошлое» на реальном кадре (шкала С, h = 5) и подложенная ошибка.

Месяц m = июль 2019 (начало 01.07.2019, следующий 01.08.2019). Цели пар с t⁺ ≥ 01.07.2019 и всё, что известно только после 01.08.2019
(прогнозы каналов, состояния, базовые ряды, RV для терциля G1), заменяются случайными числами; прогнозы строк с датой < 01.08.2019 обязаны совпасть побитно.
Мутация «закрыто + 1»: обучение месяца — пары с датой t < начала месяца (включая незакрытые) — проверка обязана это заметить.
Оператор S: среднее поправки по обучению равно 1 во всех месяцах (журнал `mean_a`).
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd

from models_v2.gl3v.t4 import c1_ladder as LD, c1_m10 as M, c1_stage as S

T0, T1 = pd.Timestamp("2019-07-01"), pd.Timestamp("2019-08-01")
NAMES = ["P1", "P1h", "X1", "X1n", "L1", "L2", "W1", "W1n", "W1s", "W1p", "U1", "U1o", "D1", "D1r"]


def _perturb(fr: pd.DataFrame, steps: list, lfb: np.ndarray, rng) -> tuple:
    """Возмущённый кадр и каналы, полученные боевой конверсией `LD.make_channels` из ВОЗМУЩЁННЫХ сырых прогнозов (№ 182 в)."""
    fut, closed = (fr["date"] >= T1).to_numpy(), (fr["tp"] >= T0).to_numpy()
    f2 = fr.copy()
    f2.loc[closed, "y"] = rng.uniform(1e-5, 1e-3, closed.sum())
    for c in ("lh", "lx", "ll", "lx42", "ll42"):
        f2[c] = np.where(fut, rng.normal(-8, 1, len(fut)), fr[c].to_numpy(float))
    for c in LD.STATE_COLS + ["ln_d0", "ln_w0", "ln_m0"]:
        v = f2[c].to_numpy(float).copy()
        v[fut] = rng.integers(0, 2, fut.sum()) if c == "e" else rng.normal(0, 1, fut.sum())
        f2[c] = v.astype(int) if c == "e" else v
    return f2, LD.make_channels(f2, steps, "C"), np.where(fut, rng.normal(-8, 1, len(fut)), lfb)


def run(m10df: pd.DataFrame) -> None:
    fr = LD.make_frame(5, "C", m10df)
    steps = S.steps_of(fr)
    chs = LD.make_channels(fr, steps, "C")
    ch, lfb = chs["geo"], chs["geo"]["H"].copy()
    rng = np.random.default_rng(0)
    f2, chs2, lfb2 = _perturb(fr, steps, lfb, rng)
    c2 = chs2["geo"]
    rows, bad = (fr["date"] < T1).to_numpy(), []
    conv = all(np.array_equal(chs[v][k][rows], chs2[v][k][rows]) for v in chs for k in "HXL")
    print("PIT конверсия каналов (L1, шкала С): будущее не влияет", "ok" if conv else "НАРУШЕНО")
    if not conv:
        bad.append("L1-конверсия")
    for nm in NAMES:
        a, la = LD.build(nm, fr, steps, ch, lfb)
        b, _ = LD.build(nm, f2, steps, c2, lfb2)
        ok = bool(np.array_equal(a[rows], b[rows]))
        means = [x["mean_a"] for x in la if "mean_a" in x and nm in ("W1", "W1s", "W1p", "U1", "U1o", "D1", "D1r")]
        s_ok = all(abs(m - 1.0) < 1e-9 for m in means)
        print(f"PIT {nm}: будущее не влияет {'ok' if ok else 'НАРУШЕНО'}; mean_T A = 1 {'ok' if s_ok else 'НАРУШЕНО'} ({len(means)} мес.)")
        if not (ok and s_ok):
            bad.append(nm)
    # терциль G1: история < d
    hist = M.rvc_map(m10df)
    h2 = {t: s.copy() for t, s in hist.items()}
    for t in h2:
        h2[t][h2[t].index >= T1] = rng.uniform(1e-4, 1e-2, int((h2[t].index >= T1).sum()))
    t_ok = bool(np.array_equal(S.top_tercile(fr, hist)[rows], S.top_tercile(fr, h2)[rows]))
    print("PIT G1 (терциль RV истории):", "ok" if t_ok else "НАРУШЕНО")
    if not t_ok:
        bad.append("G1")
    # подложенная ошибка: обучение по датам t < начала месяца (закрыто + 1)
    mut = [SimpleNamespace(start=s.start, test=s.test, train=np.flatnonzero((fr["date"] < s.start).to_numpy())) for s in steps]
    a, _ = LD.build("P1", fr, mut, ch, lfb)
    b, _ = LD.build("P1", f2, mut, c2, lfb2)
    caught = not np.array_equal(a[rows], b[rows])
    print("мутация «закрыто + 1» (P1):", "поймана" if caught else "НЕ ПОЙМАНА")
    if not caught:
        bad.append("mutation")
    if bad:
        raise SystemExit(f"PIT: нарушения {bad}")
    print("PIT: все проверки пройдены")
