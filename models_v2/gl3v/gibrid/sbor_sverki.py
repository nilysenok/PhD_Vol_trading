"""Сборка отчёта сверки `docs/plany/gibrid/sverka/SVERKA.md` (+ csv): все числа считаются здесь же (Z01).

`python3 -m models_v2.gl3v.gibrid.sbor_sverki` — пересобирает панели, сверку чисел, диагностику и отчёт.
"""
from __future__ import annotations

import contextlib
import datetime
import io

import pandas as pd

from . import analiz as diag, panel as P, puti, sverka_zapisok as proverka

OUT = proverka.OUT

OGOVORKI = """\
1. **Y2026 у XGBoost нет.** Записка XGBoost (`RYADY.md`) строк 2026 года не содержит; по его записке X-032 (`zakrytie/ZAPISKA_GIBRIDU.md`) они рядами не записаны и берутся из `period2/cells/` его копии (не читалось); в панели `PANEL_Y2026_*` столбцы XGBoost пусты (`in_xgb` = False), `v_m17` их не требует. Число «до 03.02» XGBoost из его записки X-032 здесь не сверялось: нет ряда.
2. **Тест 2019 XGBoost — строки 2019 года общего прогона (якорь 2019)**, а не отдельный прогон; у HAR-J и LightGBM (h1, h5) в файлах теста есть и валидация 2018 (`rol` = val2018), у LightGBM h22 и XGBoost — только 2019. В `PANEL_T2019_*` строки 2018 года остаются (`in_*` показывает, у кого они есть), окно М17 — 2019.
3. **v_m17 панели** = год даты прогноза в окне периода (full 2017–2025, T2019 2019, Y2026 2026), rv > 0, прогнозы всех компонент периода есть и положительны. Это общее ядро для гибрида; М17 одной компоненты по её файлу (раздел 2) считается по её собственному `v_m17`.
4. **Y2026: флаг `v_m17` в файлах LightGBM ложен** (чтение А — год ≤ 2025); при чтении он заменён на «rv > 0, потеря определена» — так считали и записки HAR-J / LightGBM. У HAR-J файла потерь Y2026 нет: потеря считается из `f` и `rv`.
5. **LightGBM h5: `loss` — среднее потерь трёх зёрен, `f` — геометрическое среднее зёрен.** QLIKE от `f` даёт меньшее число (раздел 6): по неравенству среднего арифметического и геометрического mean(1/f_s) ≥ 1/f_geo, поэтому `loss` ≥ QLIKE(f_geo); разность равна rv·(mean(1/f_s) − 1/f_geo) (тождество проверено, колонка maks_ident). Для точного М17 LightGBM h5 в панели есть зёрна `f_lgbm_z42/43/44`: `metr.m17(panel, [z42, z43, z44])` даёт число записки.
6. **Совпадение «до 6 знака»** — `round(x, 6) == round(записка, 6)`; фактические |Δ| — в столбце `delta` (максимум — в разделе 1).
7. **Тест Дибольда — Мариано не запускался**: только ряд d_t (`metr.d_t`) и обёртка над готовым `stat.core.dm_from_d`; второй реализации DM нет.
"""


def _md(df: pd.DataFrame, floats: str = "{:.6f}") -> str:
    cols = list(df.columns)
    rows = [[floats.format(v) if isinstance(v, float) and v == v else ("" if v != v else str(v)) for v in r] for r in df.itertuples(index=False)]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(r) + " |" for r in rows])


def sobrat() -> int:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = proverka.run()  # SVERKA_CHISLA.csv, SVERKA_SHA.csv
    panels = pd.DataFrame(P.zapisat(), columns=["period", "h", "stroki", "v_m17", "sha256"])
    chisla = pd.read_csv(OUT / "SVERKA_CHISLA.csv")
    sha = pd.read_csv(OUT / "SVERKA_SHA.csv")
    cov, kl, spis, ql, ob = [], [], [], [], []
    for per in P.OKNO:
        for h in puti.HORIZONTY:
            p = pd.read_parquet(P.fajl(per, h))
            cov += diag.pokrytie(p, per, h)
            s, sp = diag.klyuchi(p, per, h)
            kl.append(s)
            spis.append(sp)
            ql += diag.qlike_proverka(p, per, h)
            ob.append(dict(period=per, h=h, **diag.m17_obshchie(p, per)))
    cov, kl, ql, ob = (pd.DataFrame(x) for x in (cov, kl, ql, ob))
    rp = pd.DataFrame(diag.ryad_vs_poteri())
    for name, d in (("POKRYTIE", cov), ("KLYUCHI_SVODKA", kl), ("QLIKE", ql), ("M17_OBSHCHIE", ob), ("RYAD_POTERI", rp), ("PANELI", panels)):
        d.to_csv(OUT / f"SVERKA_{name}.csv", index=False, float_format="%.9f")
    pd.concat(spis).to_csv(OUT / "SVERKA_KLYUCHI.csv", index=False)
    do17 = int(cov["do_2017"].fillna(0).sum())
    ok = bool(chisla["sovpalo"].all() and sha["sovpalo"].all())
    t = [f"# SVERKA — Z01: сверка чтения рядов трёх компонент и общая панель гибрида ({datetime.date.today():%d.%m.%Y})",
         "Статус: разработка; данные не позже 03.02.2026 (охрана кода — 27.02.2026); отложенная выборка с 02.03.2026 не открывалась; компоненты не переобучались. "
         "Всё ниже собрано `python3 -m models_v2.gl3v.gibrid.sbor_sverki` (csv рядом: `SVERKA_*.csv`).",
         f"## 1. Итог\nЧисел записок сверено {len(chisla)}, совпало до 6 знака {int(chisla['sovpalo'].sum())}; файлов sha256 {len(sha)}, совпало {int(sha['sovpalo'].sum())}; "
         f"макс. |Δ| по числам {chisla['delta'].max():.2e}; "
         f"код возврата сверки {rc} ({'всё совпало' if ok else 'ЕСТЬ РАСХОЖДЕНИЯ'}). Прогнозов с датой до 2017 года во всех файлах: {do17}.",
         "## 2. Сверка чисел: число / записка / по файлам / |Δ| / совпало\n" + _md(chisla.assign(
             zapiska=chisla["zapiska"].map("{:.6f}".format), po_failam=chisla["po_failam"].map("{:.6f}".format),
             delta=chisla["delta"].map("{:.2e}".format), sovpalo=chisla["sovpalo"].map({True: "да", False: "НЕТ"}))),
         "## 3. sha256 входов (против записок) и панелей\n" + _md(sha[["fajl", "sha256", "sovpalo"]]) + "\n\nПанели (parquet в git не лежат: `data/` игнорируется):\n\n" + _md(panels),
         "## 4. Покрытие дат (первая и последняя дата прогноза и цели по компоненте и горизонту)\n" + _md(cov, "{:.0f}"),
         "## 5. Ключи, rv и tp между компонентами (полный список ключей вне общего ядра — `SVERKA_KLYUCHI.csv`)\n" + _md(kl, "{:.3e}"),
         "## 6. QLIKE из f и rv против `loss` файла (maks_dloss — макс. |Δ| по строкам; m17_po_loss — по файлу, m17_po_f — по f, m17_po_zernam — LightGBM h5 по зёрнам)\n" + _md(ql, "{:.9f}"),
         "## 7. М17 на общем ядре панели (`v_m17`, одни и те же строки у всех компонент)\n" + _md(ob),
         "## 8. Файл ряда против файла потерь (строк, где расходятся ключи, f или rv)\n" + _md(rp),
         "## 9. Оговорки и отступления\n" + OGOVORKI]
    (OUT / "SVERKA.md").write_text("\n\n".join(t) + "\n", encoding="utf-8")
    print(f"SVERKA.md: {len(chisla)} чисел, совпало {int(chisla['sovpalo'].sum())}; sha {int(sha['sovpalo'].sum())}/{len(sha)}; до 2017: {do17}; rc={rc}")
    return rc


if __name__ == "__main__":
    raise SystemExit(sobrat())
