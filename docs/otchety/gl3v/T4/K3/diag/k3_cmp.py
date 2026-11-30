"""K3 п. 1 — исследовательское сравнение (не выбор, (70), Ж-324 п. 2–3): MON и HS22′ рядом с действующими F3 и HS22.

Окна: dev; стресс 2020-02…04 (изученный период, не отложенная выборка); dev без весны 2020; full и 2022–2025 (просмотр, (71), (127)).
У MON и HS22′ full-рядов нет: MON не считался на full ни в одном цикле (`T3/C11/C11_FULL.md`) — ячейки «нет ряда» (лист K3-0 кодеру).
Выход: stdout и `diag/out/k3_cmp.txt`.
"""
import numpy as np

import k3_common as K

h = K.frame_full()
lines = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


p("строк ключа full:", len(h), "dev:", int(h["dev"].sum()), "max d:", h["date"].max().date(), "max t⁺:", h["tp"].max().date())
p("сверка y: max|y − y_F3| =", float(np.nanmax(np.abs(h["y"] - h["y_f3"]))), "; F3 NaN:", int(h["F3"].isna().sum()),
  "; MON NaN на dev:", int(h.loc[h["dev"], "MON"].isna().sum()), "; MON вне dev:", int(h.loc[~h["dev"], "MON"].notna().sum()))
p("сверка M22 = ½X + ½L: max|Δ| =", float(np.nanmax(np.abs(h["M22"] - (0.5 * h["lx"] + 0.5 * h["ll"])))),
  "; L канала = F3: max|ll − F3| =", float(np.nanmax(np.abs(h["ll"] - h["F3"]))),
  "; F3 = геом. NOES на dev: max|Δ| =", float(np.nanmax(np.abs((h["F3"] - h["NOES"])[h["dev"]]))))
y = h["y"].to_numpy()
for nm in ("F3", "NOES", "MON", "M22", "HS22", "HS22p", "P5"):
    m = h["dev"].to_numpy()
    p(f"М17 dev {nm:6s}", round(K.m17(h.loc[m].reset_index(drop=True), K.qlike(y[m], h.loc[m, nm].to_numpy())), 5))
for nm in ("F3", "M22", "HS22", "P5"):
    p(f"М17 full {nm:6s}", round(K.m17(h, K.qlike(y, h[nm].to_numpy())), 5))

PAIRS = [("F3", "MON", "MON против F3 (LightGBM h22: монотонность против действующей)"),
         ("HS22", "HS22p", "HS22′ против HS22 (гибрид: канал L → MON)"),
         ("F3", "HS22", "HS22 против F3 (действующий гибрид против действующего LightGBM)"),
         ("MON", "HS22", "HS22 против MON (действующий гибрид против MON)"),
         ("MON", "HS22p", "HS22′ против MON"),
         ("M22", "HS22", "HS22 против M22 (B0)"),
         ("F3L", "MON", "MON против F3L (тот же уровень: F3 + PIT-среднее ln MON − ln F3 за 252 прошлые строки) — форма сверх уровня"),
         ("F3", "F3L", "F3L против F3 — вклад одного уровня"),
         ("HS22L", "HS22p", "HS22′ против HS22L (HS22 + ⅓ того же уровня) — форма сверх уровня"),
         ("HS22", "HS22L", "HS22L против HS22 — вклад одного уровня")]
for wn, mask in K.windows(h).items():
    p("")
    p(f"## окно: {wn}; строк {int(mask.sum())}, дат {int(h.loc[mask, 'date'].nunique())}")
    for b, a, title in PAIRS:
        r = K.cmp(h, mask, b, a)
        if r is None:
            p(f"- {title}: нет ряда в окне (у MON / HS22′ нет full)")
            continue
        p(f"- {title}: М17 {r['m17_alt']} против {r['m17_base']}; Δ {r['adv_pct']:+.2f} %; DM p {r['p']}; SE {r['se_pct']} %; "
          f"MDE(2,123·SE) {r['mde_pct']} %; бумаг лучше {r['tickers']}/17; годы {r['years']}")
K.write_out("k3_cmp", lines)
