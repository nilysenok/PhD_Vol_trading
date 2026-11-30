"""K3 п. 2 — сколько доказательства может дать один шок dev при DM STAT_CARD (h = 22) и правиле R1 (б).

(1) Синтетика на датах dev h22: разность потерь d_t = −a на 62 датах весны 2020 (d 2020-02-01…04-30) и 0 вне их —
    предельный случай «чистой страховки шока» с одинаковым выигрышем в каждый день; t и p не зависят от a.
(2) То же, но выигрыш пропорционален потере HS22 дня (реальная неоднородность шока; потери HS22 опубликованы, C9).
(3) Порог Холма/Бонферрони при числе уже просмотренных вариантов семейства «уровень/режим/страховка» на dev.
Только dev; потерь новых ступеней нет. Выход: stdout и `diag/out/k3_power.txt`.
"""
import numpy as np

import k3_common as K

h = K.frame_full()
k = h.loc[h["dev"]].reset_index(drop=True)
lines = []


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


sp = ((k["date"] >= "2020-02-01") & (k["date"] <= "2020-04-30")).to_numpy()
lb = K.qlike(k["y"].to_numpy(), k["HS22"].to_numpy())
for nm, gain in (("постоянный выигрыш на 62 датах", np.where(sp, 0.05, 0.0)),
                 ("выигрыш ∝ потере HS22 дня (5 %)", np.where(sp, 0.05 * lb, 0.0))):
    r = K.dm(k, lb - gain, lb, 22)
    yrs = k["date"].dt.year.to_numpy()
    better = sum(K.m17(k, lb - gain, yrs == v) < K.m17(k, lb, yrs == v) for v in sorted(set(yrs)))
    out(f"{nm}: Δ {r['d_pct']} %, p {r['p']}, лет лучше {better} из 5 (R1 (б) требует ≥ 3)")
for N in (13, 59, 90):
    out(f"Бонферрони при N = {N}: α/N = {0.10 / N:.4f} (одностор. 0,10)")
K.write_out("k3_power", lines)
