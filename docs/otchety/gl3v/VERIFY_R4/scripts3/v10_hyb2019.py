"""Р4-V3: гибрид теста 2019 (T2019.HYB.d1_h1). (а) М17/пул из ряда своим кодом; (б) ряд = exp(ln F) боевого пути на тех же входах;
(в) PIT на 2 датах моим возмущением: y у пар с t⁺ > d умножаю на 3 (и на 1e3) — прогноз дня d не должен измениться (побитно).
Запуск из корня репозитория: python3 -W ignore docs/otchety/gl3v/VERIFY_R4/scripts3/v10_hyb2019.py (боевой D1 `t4c3.h1.d1_walk` вызывается как чёрный ящик)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(Path(__file__).parent))
import v3_core as C  # noqa: E402
from models_v2.gl3v.t4c4 import t2019h as T  # noqa: E402

h = pd.read_parquet(C.G / "T2019/T2019.HYB.d1_h1.parquet")
h["date"] = pd.to_datetime(h["date"])
y = h.rv.to_numpy()
f = h.f_s0.to_numpy()
q = y / f - np.log(y / f) - 1
s = pd.Series(q)
print(f"(а) строк {len(h)}, бумаг {h.ticker.nunique()}, даты {h.date.min().date()}..{h.date.max().date()}, rv>0: {(y > 0).all()}")
print(f"    М17 = {s.groupby(h.ticker.to_numpy()).mean().mean():.6f}, пул = {s.mean():.6f}  (T2019.csv: 0.2657 / 0.2657)")

# B0 = L, 2019
Lf = C.rd("data/regen/gl3v/T3/T3c5.F2f.full.h1.s0.parquet")
L19 = Lf[(Lf.date >= "2019-01-01") & (Lf.date <= "2019-12-31") & (Lf.rv > 0)]
qL = L19.rv / L19.f - np.log(L19.rv / L19.f) - 1
print(f"    B0 = L (F2f) 2019: М17 {qL.groupby(L19.ticker.to_numpy()).mean().mean():.6f}; гибрид против L, %: "
      f"{100 * (1 - s.groupby(h.ticker.to_numpy()).mean().mean() / qL.groupby(L19.ticker.to_numpy()).mean().mean()):.2f}")
mm = h.merge(L19[["date", "ticker", "rv", "f"]], on=["date", "ticker"], suffixes=("", "_L"))
print(f"    rv гибрида = rv ряда L на 4284 ключах: {len(mm) == 4284 and np.allclose(mm.rv, mm.rv_L, rtol=1e-12)}; доля строк f == f_L: {(mm.f_s0 == mm.f).mean():.3f}")

# (б) боевой путь на тех же входах
lframe = Lf[Lf.date <= "2019-12-31"]
tp, m10 = T.load_inputs()
fr = T.pair_frame(lframe, tp, m10)
base = T.forecast(fr)
m19 = (fr.date.dt.year == 2019).to_numpy()
out = fr.loc[m19, ["date", "ticker", "y"]].assign(f=np.exp(base[m19]))
cmp_ = h.merge(out, on=["date", "ticker"], how="inner")
print(f"(б) боевой путь на тех же входах: строк {len(cmp_)}, max|f_s0 − exp(ln F)| = {np.abs(cmp_.f_s0 - cmp_.f).max():.3e}")

# (в) PIT на двух датах
for d in ("2019-01-03", "2019-12-30"):
    d = pd.Timestamp(d)
    rows = (fr.date == d).to_numpy()
    for k in (3.0, 1e3):
        alt = fr.assign(y=np.where((fr.tp > d).to_numpy(), fr.y.to_numpy(float) * k, fr.y.to_numpy(float)))
        a2 = T.forecast(alt)
        print(f"(в) PIT d={d.date()} x{k:g}: пар с t⁺ > d подменено {int((fr.tp > d).sum())}; строк дня d {int(rows.sum())}; "
              f"max|Δ ln F дня d| = {np.abs(a2[rows] - base[rows]).max():.1e}; max|Δ ln F всего 2019| = {np.abs(a2[m19] - base[m19]).max():.1e}")
# контроль чувствительности: константный множитель (x3) теста автора НЕ различим (ln A сдвигается на константу, нормировка её убирает)
rng = np.random.default_rng(7)
noise = np.exp(rng.normal(0, 1.0, len(fr)))   # случайный множитель на строку: не константа
cl = (fr.tp <= pd.Timestamp("2018-12-31")).to_numpy()
alt = fr.assign(y=np.where(cl, fr.y.to_numpy(float) * 3.0, fr.y.to_numpy(float)))
print(f"(г1) контроль: y закрытых пар x3 (константа): max|Δ ln F 2019| = {np.abs(T.forecast(alt)[m19] - base[m19]).max():.3e}")
alt = fr.assign(y=np.where(cl, fr.y.to_numpy(float) * noise, fr.y.to_numpy(float)))
print(f"(г2) контроль: y закрытых пар x lognormal(0,1) по строкам: max|Δ ln F 2019| = {np.abs(T.forecast(alt)[m19] - base[m19]).max():.3e} (должно быть > 0)")
# (в2) PIT нерегулярным возмущением: y открытых пар (t⁺ > d) x lognormal по строкам
for d in ("2019-01-03", "2019-06-28", "2019-12-30"):
    d = pd.Timestamp(d)
    op = (fr.tp > d).to_numpy()
    rows = (fr.date == d).to_numpy()
    alt = fr.assign(y=np.where(op, fr.y.to_numpy(float) * noise, fr.y.to_numpy(float)))
    a2 = T.forecast(alt)
    print(f"(в2) PIT d={d.date()}: y пар t⁺ > d x lognormal ({int(op.sum())} пар): max|Δ ln F дня d| = {np.abs(a2[rows] - base[rows]).max():.1e}; "
          f"max|Δ ln F 2019| = {np.abs(a2[m19] - base[m19]).max():.1e}")
# (в3) возмущение самой цели дня d и всех будущих целей, но НЕ закрытых: уже включено в (в2); добавим xD открытых строк (состояние дня > d)
alt = fr.assign(xD=np.where((fr.date > pd.Timestamp("2019-01-03")).to_numpy(), fr.xD.to_numpy(float) * 5 + 3, fr.xD.to_numpy(float)))
rows = (fr.date == pd.Timestamp("2019-01-03")).to_numpy()
print(f"(в3) состояние xD строк дат > 2019-01-03 искажено: max|Δ ln F дня 2019-01-03| = {np.abs(T.forecast(alt)[rows] - base[rows]).max():.1e}")
