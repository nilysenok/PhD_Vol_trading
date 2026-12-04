"""Диагностика листа В11-H22R6 одной командой: `python3 -W ignore docs/plany/lgbm/gipotezy_h22_r6/diag/diag_r6.py --write | --check` (из корня копии).

Первая строка — воспроизведение базы ENS.K (М17 dev 0,434424). Только dev (t⁺ ≤ 31.12.2021); обучений бустинга нет; дивидендные данные и K1 не используются.
--write пишет таблицы C*/G* и мета; --check пересчитывает и сверяет с записанными (допуск 2e-6), ничего не пишет.
Таблицы: C1–C8 — описание (до плана), G1–G3 — гипотезы по `PLAN_R6.md`, G4 и C9 — справочно, добавлены после просмотра G1 (`r6_dop.py`).
"""
from __future__ import annotations

import sys

import pandas as pd

import r6_conc
import r6_dop
import r6_feat
import r6_gip
import r6_lib as R


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("использование: diag_r6.py --write | --check")
        return 2
    write = argv[0] == "--write"
    k = R.K()
    m_file, m_new = k.m17(k.ens_file), k.m17(k.ens)
    print(f"ENS.K М17 dev: файл {m_file:.6f}, пересчёт {m_new:.6f}, max |Δ ln F| {k.dlnf:.1e}; записано в задании {R.M17_BASE:.6f}")
    if abs(m_new - R.M17_BASE) > 5e-7 or k.dlnf > 1e-12:
        print("отказ: база не воспроизведена")
        return 1
    print(f"max t⁺ {k.tp.max().date()}; max d {k.D['date'].max().date()}; строк {len(k.D)}; зёрна ENS.K: " + " / ".join(f"{k.m17(k.ens_s[s]):.6f}" for s in R.SEEDS))
    out = {}
    out.update(r6_conc.tables(k))
    out["C7_izvestno_na_d.csv"] = r6_feat.known_table(k)
    out["C8_nochnoy_razryv.csv"] = r6_feat.night_share(k)
    out.update(r6_gip.tables(k))
    out.update(r6_dop.tables(k))
    n_desc = sum(len(df) for name, df in out.items() if name.startswith("C"))
    n_hyp = len(out["G1_gipotezy.csv"]) * 2 + len(out["G2_orakuly.csv"])
    n_after = len(out["G4_gamma1_posle_prosmotra.csv"])
    meta = pd.DataFrame([{"база": "H22-11.ENS.K", "M17_файл": m_file, "M17_пересчёт": m_new, "max_dlnF": k.dlnf, "max_tp": str(k.tp.max().date()),
                          "строк_dev": len(k.D), "строк_описания_C": n_desc, "строк_гипотез_с_контролями_и_оракулами": n_hyp, "строк_после_просмотра": n_after}])
    out["Q0_meta.csv"] = meta
    out["READ_FILES_R6.csv"] = pd.DataFrame(R.READ).drop_duplicates(subset=["file"]).reset_index(drop=True)[["file", "root"]]
    for name in out:
        R.guard_path(name)
    bad = R.compare(out, R.HERE, write)
    for _, r in out["G1_gipotezy.csv"].iterrows():
        print(f"{r['ряд']}: к ENS.K {r['к_ENSK_%']:+.2f} %; без t⁺ 2020-02…04 {r['без_t+_2020-02…04_%']:+.2f} %; без 2020 {r['без_2020_%']:+.2f} %; лет {r['лет_лучше']}; "
              f"p {r['p_DM']:.3f}; зёрна {r['зёрна_%']}; контроль {r['контроль_%']:+.2f} %; критерий {r['критерий']}")
    print(f"строк описания {n_desc}; строк гипотез (кандидаты, контроли, оракулы) {n_hyp}; справочных после просмотра {n_after}")
    if write:
        print("write: OK")
        return 0
    if bad:
        print("check: расхождения " + "; ".join(bad))
        return 1
    print("check: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
