"""Диагностика листа В9-H22R4 (LightGBM h22, четвёртый набор гипотез над ENS). Только dev (t⁺ ≤ 31.12.2021), сохранённые ряды и панель RV; обучений бустинга нет.

Запуск из корня копии:  python3 -W ignore docs/plany/lgbm/gipotezy_h22_r4/diag/diag_r4.py --write | --check
--write пишет таблицы Q*.csv рядом со скриптом; --check пересчитывает и сверяет (ничего не пишет). Первая строка вывода — воспроизведение базы ENS.
Варианты и критерии записаны до счёта: PLAN_R4.md. Строки «после просмотра» — расширение после первого прогона (помечены, в Q8 не входят).
Все числа — «потолок / диагностика».
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import r4_lib as R  # noqa: E402
import r4_lin  # noqa: E402
import r4_razbros  # noqa: E402
import r4_sloi  # noqa: E402
import r4_sostav  # noqa: E402

TABS = {"Q1": "Q1_sostav.csv", "Q2": "Q2_sloi_po_bumage.csv", "Q3": "Q3_yakorya.csv", "Q4": "Q4_smeshchenie.csv", "Q5": "Q5_razbros.csv",
        "Q6": "Q6_sglazh_tsel.csv", "Q7": "Q7_h5.csv", "Q8": "Q8_vybor.csv"}
NOT_CAND = ("справочно", "оракул", "после просмотра")


def build() -> tuple:
    K = R.K()
    d_ens = float(np.abs(np.log(K.ens / K.ens_file)).max())
    head = f"ENS М17 dev: файл {K.m17(K.ens_file):.6f}, пересчёт {K.m17(K.ens):.6f}, max |Δ ln F| {'≤ 1e-12' if d_ens <= 1e-12 else f'{d_ens:.2e} — РАСХОЖДЕНИЕ'}"
    if abs(K.m17(K.ens) - R.M17_ENS) > 5e-7 or d_ens > 1e-12:
        raise SystemExit(head)
    orig, store = K.row, {}

    def row(tab, name, f, kind, seeds=None, ctrl=None, note=""):
        r = orig(tab, name, f, kind, seeds, ctrl, note)
        if seeds is not None and not any(w in kind for w in NOT_CAND):
            store[name] = (f, seeds)
        return r
    K.row = row
    rows, _ = r4_sostav.build(K)
    rows += r4_sloi.build(K) + r4_razbros.build(K) + r4_lin.build(K)
    names = list(store)
    pk, ix = K.pit_pick([K.ens] + [store[n][0] for n in names])
    pks = {s: K.pit_pick([K.ens_s[s]] + [store[n][1][s] for n in names])[0] for s in R.SEEDS}
    codes = np.unique(K.D["date"].to_numpy(), return_inverse=True)[1]
    rnd = np.random.default_rng(0).integers(0, len(names) + 1, codes.max() + 1)[codes]
    ctrl = np.column_stack([K.ens] + [store[n][0] for n in names])[np.arange(len(rnd)), rnd]
    share = np.bincount(ix, minlength=len(names) + 1) / len(ix)
    top = "; ".join(f"{(['ENS'] + names)[j]} {share[j]:.2f}" for j in np.argsort(-share)[:5])
    rows.append(K.row("Q8", f"PIT-выбор из всех {len(names)} рядов-кандидатов Q1–Q7 (или ENS)", pk, "PIT", seeds=pks, ctrl=ctrl,
                      note=f"доля строк по выбору: {top}; контроль — случайный выбор ряда на дату (зерно 0)"))
    best = max((r for r in rows if r["табл"] != "Q8" and not any(w in r["вид"] for w in NOT_CAND)), key=lambda r: r["к_ENS_%"])
    rows.append(dict(best, табл="Q8", ряд="оракул: лучшая строка Q1–Q7 по dev — " + best["ряд"], вид="оракул, не ожидание"))
    T = pd.DataFrame(rows)
    T.loc[T["вид"].str.contains("оракул, не"), "R2_к_ENS"] = "оракул"
    out = {fn: T[T["табл"] == t].reset_index(drop=True) for t, fn in TABS.items()}
    D = K.D
    meta = pd.DataFrame([{"строк_dev": len(D), "бумаг": D["ticker"].nunique(), "дата_с": str(D["date"].min().date()), "дата_по": str(D["date"].max().date()),
                          "max_t+": str(D["tp"].max().date()), "M17_ENS_файл": K.m17(K.ens_file), "M17_ENS_пересчёт": K.m17(K.ens), "max_dln_ENS": d_ens,
                          "ENS_зёрна_к_ENS_%": " / ".join(f"{K.eff(K.ens_s[s]):+.3f}" for s in R.SEEDS), "строк_гипотез": len(T),
                          "кандидатов_в_Q8": len(names)}])
    out["Q0_meta.csv"] = meta
    out["READ_FILES_R4.csv"] = pd.DataFrame(R.READ).drop_duplicates().sort_values("file").reset_index(drop=True)
    return out, head


def main(a: list) -> int:
    if a not in (["--write"], ["--check"]):
        print("использование: diag_r4.py --write | --check")
        return 2
    out, head = build()
    print(head)
    m = out["Q0_meta.csv"].iloc[0]
    print(f"строк dev {m['строк_dev']}, max t⁺ {m['max_t+']}, дата прогноза по {m['дата_по']}; входов {len(out['READ_FILES_R4.csv'])}; строк гипотез {m['строк_гипотез']}")
    bad = R.compare(out, HERE, a == ["--write"])
    if a == ["--write"]:
        print("write: OK, файлов", len(out))
        return 0
    print("check: OK" if not bad else f"check: РАСХОЖДЕНИЕ {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
