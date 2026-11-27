"""Р1-C: закрытие LSTM и GRU (Ж-312, толкование (12)) — `docs/otchety/gl3v/M7/NN_CLOSE.md`, `NN_CLOSE_TAB.csv`, `NN_FREEZE.json`.

python3 -W ignore -m models_v2.gl3v.m7z.nn_close --write | --check | --check-known | --freeze REF
Любой другой аргумент и запуск без аргумента — отказ (rc 2), ничего не пишется. `--check` пересобирает всё из сохранённых рядов и сверяет
с файлами и sha рядов в NN_FREEZE.json, ничего не пишет; красный — только расхождение рядов или чисел (толкование (14)), изменённый код — предупреждение.
`--freeze REF` пишет NN_FREEZE.json (коммит REF, sha кода и рядов), существующий файл не перезаписывает; перед `--write` заморозка должна существовать (sha кода в шапке отчёта — из неё). Нейросети не обучаются, код `nn.py` и ряды `M7-*` не меняются; расчёт — чтение рядов и кэша.
"""
from __future__ import annotations

import hashlib
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data as D
from models_v2.gl3v.common import evalq, m17

from . import frz
from . import nn_close_acc as A
from . import nn_close_tab as T
from ..m7 import spec

OUTDIR = spec.ROOT / "docs/otchety/gl3v/M7"
MD, CSV, FREEZE = OUTDIR / "NN_CLOSE.md", OUTDIR / "NN_CLOSE_TAB.csv", OUTDIR / "NN_FREEZE.json"
PRINTED = {("lstm", 1): 0.372, ("lstm", 5): 0.435, ("lstm", 22): 0.485, ("gru", 1): 0.399, ("gru", 5): 0.411, ("gru", 22): 0.503}  # блок Ж-312, разд. 4
W19, W39, WDEV, WFULL = "2019, общие ключи", "2019, 3 910 строк", "dev 2017–2021", "full 2017–2025"
WINS = (W19, W39, WDEV, WFULL)
CODE = [spec.ROOT / "models_v2/gl3v/m7" / f for f in ("nn.py", "run.py", "spec.py")] + \
       [spec.ROOT / "models_v2/gl3v/m7z" / f for f in ("nn_close.py", "nn_close_tab.py", "nn_close_acc.py", "nn_close_known.py", "frz.py")] + \
       [spec.ROOT / "models_v2/gl3v/common" / f for f in ("data.py", "evalq.py", "m17.py", "stats.py", "reestr.py")]
DM_PAIRS = [("k0", "lstm"), ("k0", "gru"), ("k0", "const"), ("k0", "gjrnow"), ("const", "lstm"), ("const", "gru")]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frozen_code_sha() -> str:
    """sha кода, записанный в заморозке при расчёте (толкование (14)); текущий код в текст отчёта не входит — иначе правка общего кода краснит закрытый отчёт."""
    fz = frz.load(FREEZE)
    return fz["code_sha"] if fz else "нет заморозки"


def md(df: pd.DataFrame, fmt: str = "{:.4f}") -> str:
    cell = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)  # noqa: E731
    rows = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(rows + ["| " + " | ".join(cell(v) for v in r) + " |" for r in df.itertuples(index=False)])


def evidence(m: str, h: int) -> dict:
    """Сохранённый печатный ряд (3 910) против ряда M7 того же года: ключи, цели, прогнозы, зёрна. Только чтение."""
    d = T.read_nn(m, "dev", h)
    d = d[d["date"].dt.year == 2019]
    s = T.saved(m, h).rename(columns={"rv": "rv_s", "f": "f_s"})
    j = d.merge(s, on=["date", "ticker"], how="left", indicator=True)
    k, miss = j[j["_merge"] == "both"].copy(), j[j["_merge"] != "both"]
    first22 = d.sort_values("date").groupby("ticker").head(22)
    mq = lambda rv, f: float(k.assign(q=evalq.qlike(rv, f)).groupby("ticker")["q"].mean().mean())  # noqa: E731  М17 на строках k
    seeds = [mq(k["y"], np.exp(k[f"yh{x}"])) for x in spec.SEEDS]
    ls, lm = mq(k["rv_s"], k["f_s"]), mq(k["y"], k["f"])
    lr = np.log(k["f_s"] / k["f"])
    cs = [np.corrcoef(k[f"yh{a}"], k[f"yh{b}"])[0, 1] for a, b in ((42, 43), (42, 44), (43, 44))]
    return {"n_m7": len(d), "n_saved": len(k), "n_drop": len(miss), "drop_first22": set(zip(miss["date"], miss["ticker"])) == set(zip(first22["date"], first22["ticker"])),
            "rv_rel": float((k["rv_s"] / k["y"] - 1).abs().max()), "q_saved": ls, "q_m7": lm, "seed_min": min(seeds), "seed_max": max(seeds),
            "in_range": min(seeds) <= ls <= max(seeds), "ln_med": float(lr.median()), "ln_sd": float(lr.std()),
            "corr": float(np.corrcoef(np.log(k["f_s"]), np.log(k["f"]))[0, 1]), "corr_seed_min": float(min(cs))}


def printed_q(m: str, h: int) -> tuple[float, float]:
    """М17 и D1 печатного ряда на его 3 910 строках."""
    L = evalq.align({"x": T.saved(m, h)})
    return float(m17.m17(m17.per_ticker(L, ["x"], (2019,)))["x"]), float(evalq.d1(L, ["x"], (2019,))["x"])


def compute() -> dict:
    panels = {sc: D.load(sc) for sc in ("dev", "full")}
    R = {"L": {}, "met": {}, "rob": {}, "dm": {}, "var": {}, "ev": {}, "print": {}, "irao": {}}
    ad = T.artefact_dates("IRAO")
    ir = panels["dev"][(panels["dev"]["ticker"] == "IRAO") & panels["dev"]["date"].isin(ad)]
    irao = panels["dev"][panels["dev"]["ticker"] == "IRAO"].sort_values("date").reset_index(drop=True)
    R["art"] = {"dates": [d.date().isoformat() for d in ad], "rv": float(ir["rv"].iloc[0]), "sd": T.feature_sd(irao, 1, 2019)}
    for h in T.HS:
        Ld, Lf = T.build_L("dev", h, panels["dev"]), T.build_L("full", h, panels["full"])
        L19 = Ld[Ld["year"] == 2019].reset_index(drop=True)
        R["L"][h] = {W19: (L19, (2019,)), W39: (T.restrict(L19, T.keys_3910(h)), (2019,)), WDEV: (Ld, T.YEARS["dev"]), WFULL: (Lf, T.YEARS["full"])}
        for w, (L, y) in R["L"][h].items():
            R["met"][(w, h)] = T.metrics(L, list(T.MODELS), y)
            R["met"][(w, h)]["n"] = int(L["year"].isin(y).sum())
        for w in (WDEV, WFULL):
            L, y = R["L"][h][w]
            R["rob"][(w, h)], R["dm"][(w, h)] = T.robust_vs_k0(L, y), T.dm_rows(L, y, h, DM_PAIRS)
        for v in T.CONST_VARIANTS:   # М17 константы другого определения на общих ключах (L пересобирается с тем же набором ключей)
            Lv = {sc: T.build_L(sc, h, panels[sc], v) for sc in ("dev", "full")}
            sel = {W19: (Lv["dev"], (2019,)), WDEV: (Lv["dev"], T.YEARS["dev"]), WFULL: (Lv["full"], T.YEARS["full"])}
            R["var"][(v, h)] = {w: float(T.metrics(L, ["const"], y)["M17"].iloc[0]) for w, (L, y) in sel.items()}
            R["irao"][(v, h)] = (T.const_f(irao, h, 2019, v), float(m17.per_ticker(Lv["dev"], ["const"], (2019,)).loc["IRAO", "const"]))   # константа и QLIKE IRAO, тест 2019
        for m in T.NN:
            R["ev"][(m, h)], R["print"][(m, h)] = evidence(m, h), printed_q(m, h)
    c = A.cache_table()
    R |= {"cache": c, "acc": A.acceptance(c), "steps": A.by_step(c), "cons": A.consistency(c, panels["full"]), "repro": A.repro_cache_key()}
    return R


def s1(R: dict) -> str:
    rows, drows = [], []
    for h in T.HS:
        for m in T.NN:
            e, (pm, pd1) = R["ev"][(m, h)], R["print"][(m, h)]
            if round(pm, 3) != PRINTED[(m, h)]:
                raise SystemExit(f"{m} h={h}: сохранённый ряд {pm:.4f} не округляется до напечатанного {PRINTED[(m, h)]}")
            m39, m19 = (R["met"][(w, h)].loc[m, "M17"] for w in (W39, W19))
            rows.append([h, T.LABEL[m], PRINTED[(m, h)], pm, pd1, m39, m19, m39 - pm, m19 - m39])
            drows.append([h, T.LABEL[m], e["n_m7"], e["n_saved"], e["n_drop"], "да" if e["drop_first22"] else "нет", f"{e['rv_rel']:.1e}", e["ln_med"], e["ln_sd"],
                          e["corr"], e["corr_seed_min"], f"{e['seed_min']:.4f} – {e['seed_max']:.4f}", "да" if e["in_range"] else "нет"])
    a = pd.DataFrame(rows, columns=["h", "модель", "напечатано", "сохранённый ряд, М17 (3 910)", "то же, D1", "M7 на 3 910, М17", "M7 на общих ключах, М17",
                                    "запуск: M7(3 910) − сохранённый", "строки: M7(общие) − M7(3 910)"])
    b = pd.DataFrame(drows, columns=["h", "модель", "строк M7 2019", "совпало с сохранённым", "выпало", "выпавшие = первые 22 сессии бумаги", "макс. отн. разность цели",
                                     "медиана ln(F сохр./F M7)", "СКО ln", "corr(ln F сохр., ln F M7)", "мин. corr между зёрнами M7", "QLIKE зёрен M7 на 3 910 (мин – макс)",
                                     "сохранённый в размахе зёрен"])
    return ("## 1. Тест 2019: напечатанные числа\n\nПанель 2019 сбалансирована (по 230 строк у печатного ряда и по 252 у M7 на бумагу), поэтому М17 и D1 совпадают "
            "(пул = среднее по 17).\n\n" + md(a) + "\n\nДоказательства (все из файлов; цели и ключи — `M7-*-dev_h*` и `test_2019/{lstm,gru}_h*`):\n\n" + md(b, "{:.3f}")
            + "\n\nВывод. (1) **Разные строки.** Печатный ряд — 3 910 строк; ряд M7 и HAR-J К0 — 4 284. Выпавшие строки — первые 22 сессии 2019 года каждой бумаги "
              "(столбец «выпавшие = …»); цели у общих строк совпадают. Столбец «строки» — вклад этого различия. (2) **Другой запуск.** На одних и тех же 3 910 строках "
              "прогнозы сохранённого ряда не воспроизводятся рядом M7: корреляция ln F ниже корреляции между зёрнами M7, медиана ln-отношения не нулевая; столбец «запуск» — "
              "вклад этого различия. Производящий запуск в репозитории не найден (`M7_CARD.md`, разд. 5), поэтому какая именно часть спецификации различается "
              "(сбор признаков, зёрна, эпохи, окно обучения), — **не установлено**; предположения не проверялись. Число напечатано как есть, воспроизвести его нельзя.\n")


def cell(r) -> str:
    return f"{r['M17']:.4f} / {r['D1']:.4f}"


def s2(R: dict) -> str:
    rows = [[h, T.LABEL[m]] + [cell(R["met"][(w, h)].loc[m]) for w in WINS] for h in T.HS for m in T.MODELS]
    n = "; ".join(f"h = {h}: " + ", ".join(f"{R['met'][(w, h)]['n'].iloc[0]}" for w in WINS) for h in T.HS)
    return ("## 2. М17 / D1 на общих ключах (LSTM, GRU, константа, GJR σ² дня t — ссылочно, HAR-J К0)\n\nЯчейка — «М17 / D1». Ключи — пересечение рядов "
            f"всех пяти моделей; окна: {', '.join(WINS)}. Строк по окнам ({' / '.join(WINS)}): {n}. Окно dev — **строго** пары с t⁺ ≤ 31.12.2021 "
            "(ряды `M7-*-dev`); в `M17_ALL.csv` окно dev берётся из рядов full по годам 2017–2021 и включает даты декабря 2021 с целью в 2022 — числа dev отличаются.\n\n"
            + md(pd.DataFrame(rows, columns=["h", "ряд"] + list(WINS))) + "\n")


def s3(R: dict) -> str:
    out = ["## 3. Устойчивость против HAR-J К0 (`m17.robust`, база — К0; «равно» при |разность QLIKE бумаги| ≤ 1e-9)\n"]
    for w in (WDEV, WFULL):
        rows = []
        for h in T.HS:
            for m in ("lstm", "gru", "const"):
                r = R["rob"][(w, h)][m]
                rows.append([h, T.LABEL[m], r["m17"], r["median"], f"{r['min']:.3f} ({r['min_ticker']})", f"{r['max']:.3f} ({r['max_ticker']})", r["std"],
                             f"{r['n_impr']} / {r['n_worse']} / {r['n_eq']}", f"{r['loto']['min']:.4f} – {r['loto']['max']:.4f}"]
                            + [r["crisis"][k] for k in ("без 2020", "без 2022", "только 2020", "только 2022")])
        cols = ["h", "ряд", "М17", "медиана", "мин (бумага)", "макс (бумага)", "СКО", "лучше / хуже / равно К0", "LOTO мин – макс", "без 2020", "без 2022", "только 2020", "только 2022"]
        out.append(f"### {w}\n\n" + md(pd.DataFrame(rows, columns=cols)) + "\n")
    return "\n".join(out)


def s4(R: dict) -> str:
    out = ["## 4. DM, Ньюи–Уэст по дневному ряду средней разности (лаг max(h−1, 1), N(0,1)); t > 0 — «второй» ряд лучше «первого»; p1 — односторонний, p2 — двусторонний; "
           "без поправки на множественность\n"]
    for w in (WDEV, WFULL):
        d = pd.concat([R["dm"][(w, h)].assign(h=h) for h in T.HS])
        d["первый (база)"], d["второй"] = d["base"].map(T.LABEL), d["alt"].map(T.LABEL)
        out.append(f"### {w}\n\n" + md(d[["h", "первый (база)", "второй", "T", "mean_diff", "t_nw", "p1", "p2"]].rename(columns={"mean_diff": "средняя разность потерь", "t_nw": "t NW"}), "{:.4f}") + "\n")
    cnt = lambda a, b: sum(1 for w in (WDEV, WFULL) for h in T.HS if R["met"][(w, h)].loc[a, "M17"] < R["met"][(w, h)].loc[b, "M17"])  # noqa: E731
    sig = lambda a, b, bad=False: sum(1 for w in (WDEV, WFULL) for h in T.HS for r in R["dm"][(w, h)].itertuples()  # noqa: E731
                                      if (r.base, r.alt) == (b, a) and ((r.p1 > 0.95) if bad else (r.p1 < 0.05)))
    out.append("Сводка по шести ячейкам dev/full × h: " + "; ".join(
        f"{T.LABEL[a]} лучше {n} по М17 в {cnt(a, b)} (значимо лучше при p1 < 0.05 — в {sig(a, b)}, значимо хуже при p1 > 0.95 — в {sig(a, b, True)})" for a, b, n in
        (("lstm", "k0", "HAR-J К0"), ("gru", "k0", "HAR-J К0"), ("lstm", "const", "константы"), ("gru", "const", "константы"))) + ".\n")
    return "\n".join(out)


def s5(R: dict) -> str:
    a = R["acc"].rename(columns={"n_train": "обучений", "seed": "доля зёрен best = 1", "all3": "доля шагов: best = 1 у всех 3 зёрен", "any": "доля шагов: у хотя бы одного зерна"})
    dev = R["acc"][(R["acc"]["h"] == "все") & R["acc"]["окно"].str.startswith("dev")]
    ok = bool((dev[["seed ≤ 5 %", "all3 ≤ 5 %", "any ≤ 5 %"]] == "да").all().all())
    return ("## 5. Правило приёмки карточки: доля шагов с лучшей эпохой = 1 ≤ 5 %\n\n" + f"**Правило приёмки: {'выполнено' if ok else 'не выполнено'}** (dev, любое из трёх прочтений, обе сети). "
            "Шаг = одно обучение (бумага × h × год шага) на 3 зерна; карточка (разд. 3) не уточняет, считать зёрна или шаги, поэтому даны три прочтения. Правило относится к dev "
            "(2017–2021); строки «все шаги» — для сравнения с `M7_REPORT.md`, где показатель напечатан без вывода о приёмке. Ряды M7 использованы как есть.\n\n"
            + md(a, "{:.3f}") + "\n\nПо шагам (все h):\n\n" + md(R["steps"].rename(columns={"n_train": "обучений"}), "{:.3f}")
            + "\n\nЛучшая эпоха = 1 означает: ошибка на валидации не улучшилась ни разу после первой эпохи; прогноз берётся с весами первой эпохи. "
              "Влияние на качество здесь не оценивалось (шаги с флагом сидят в разных годах, сравнение их потерь смешало бы год и флаг).\n")


def s6(R: dict) -> str:
    rows = []
    for h in T.HS:
        for v, lab in (("mean_tr", "константа: среднее RV обучающей части шага (основная, лист)"), ("mean_cl", "вариант: среднее RV закрытых пар t⁺ ≤ 31.12.(Y−1)"),
                       ("gmean_tr", "вариант: exp(среднее ln RV) обучающей части шага"),
                       ("mean_noart", "ДИАГНОСТИКА Н-2 (не основная): среднее RV обучающей части шага без пар с целью в дату артефакта данных")):
            rows.append([h, lab] + [R["var"][(v, h)][w] for w in (W19, WDEV, WFULL)])
        rows += [[h, T.LABEL[m]] + [R["met"][(w, h)].loc[m, "M17"] for w in (W19, WDEV, WFULL)] for m in ("lstm", "gru", "gjrnow", "k0")]
    return ("## 6. Контроль «константа по бумаге» и сравнение с GJR σ² дня t и HAR-J К0\n\nПрогноз бумаги на шаге Y — одно число: среднее RV пар обучения шага NN "
            "(`nn.split`: t⁺ ≤ 31.12.(Y−2); пары с 2014 года — из панели). Определение «среднее RV» взято из листа до расчёта; два других задают чувствительность "
            "(выбора по ним нет). Таблица — М17 на общих ключах:\n\n" + md(pd.DataFrame(rows, columns=["h", "ряд", W19, WDEV, WFULL]))
            + "\n\nDM констант и GJR σ² дня t против HAR-J К0, и сетей против константы — в разд. 4. Расхождение с оценкой аналитика (`docs/cikly/k1_n2.md`: константа exp(mean ln y) "
              "по парам 2017 года бьёт сети на h = 22 в 2019): здесь константа по всем парам обучения шага (с 2014 года), и вывод от определения константы зависит — см. строки таблицы.\n"
            + s6_art(R))


def s6_art(R: dict) -> str:
    """Н-2: строка константы без пары-артефакта — только диагностика; причина завышения М17 константы и отличие правила данных GJR от остальных моделей."""
    a, (sd1, sd0) = R["art"], R["art"]["sd"]
    rows = [[h, R["irao"][("mean_tr", h)][0], R["irao"][("mean_noart", h)][0], R["irao"][("mean_tr", h)][1], R["irao"][("mean_noart", h)][1],
             R["var"][("mean_tr", h)][W19], R["var"][("mean_noart", h)][W19]] for h in T.HS]
    cols = ["h", "константа IRAO, как есть", "константа IRAO без пары-артефакта", "QLIKE IRAO 2019, как есть", "QLIKE IRAO 2019, без пары",
            "М17 константы 2019, как есть", "М17 константы 2019, без пары"]
    return ("\n### Н-2. Строка «константа без пары-артефакта IRAO» — только диагностика\n\n"
            f"Причина. В панели RV (шкала О), на которой учатся сети и константа, у IRAO дата {', '.join(a['dates'])} имеет RV = {a['rv']:.2f}: бар 10:00 с доходностью "
            "больше 20 000 б.п. (цена ×7, возврата за ним нет) — смена масштаба цены, а не волатильность. Правило данных M7 «бар |r| > 20 000 б.п. := 0» действует "
            "**только у GJR** (`m7/gjr.py`); сети (`nn.py`), контроль «константа» и остальные модели программы получают этот день как есть. "
            f"Одно наблюдение раздувает и среднее RV обучения (константа IRAO), и разброс входа: СКО признака `rv` у IRAO в обучении шага 2019 — {sd1:.4f} с этим днём и {sd0:.5f} без него "
            f"(при стандартизации по СКО с этим днём обычные дни занимают {sd0 / sd1:.4f} шкалы признака). Тот же день объясняет 0,501 печатного GJR (`GJR_REPORT.md`, разд. 1).\n\n"
            + md(pd.DataFrame(rows, columns=cols), "{:.5f}")
            + "\n\nСтрока «без пары-артефакта» не заменяет основную константу (определение «среднее RV обучения шага» объявлено до расчёта) и не влияет на выводы разд. 3–5 о сетях; "
              "она показывает, что часть преимущества «сети лучше константы» получена за счёт одного бара. Данные не правятся; переобучение сетей на данных без артефакта — "
              "отдельный id и решение класса A, здесь не делалось.\n")


def s7(R: dict) -> str:
    cons, rp = R["cons"], R["repro"]
    return ("## 7. Ключ кэша нейросетей — только имя файла (не исправлялся)\n\nГде: `m7/run.py` — `cache_path` = `{arch}_{TICKER}_h{h}_{Y}.parquet`; `run_nn` пропускает шаг, если файл есть "
            "(`if p.exists(): continue`). В ключ не входят code_sha, `params_sha` (эпохи, зёрна, сеть, признаки), sha панели (Д5, класс № 214). `guard` сверяет code_sha реестра с "
            "текущим кодом, но не ключ кэша и не `params_sha`.\n\nВоспроизведение — настоящий `run.run_nn` на временном каталоге с заглушкой вместо `nn.run_step` (обучения нет); "
            "после смены `spec.EPOCHS` 50 → 100 второй запуск берёт старый файл:\n\n" + md(pd.DataFrame([rp])) + "\n\nУстаревших файлов в боевом кэше нет — пересчёт ключей без счёта "
            "(`nn.split` по текущей панели: n_train, n_val, число и границы дат прогноза; эпохи ≤ `EPOCHS`):\n\n" + md(pd.DataFrame([cons]))
            + "\n\nПравка (вне листа, код закрыт): ключ = хэш (code_sha, `params_sha`, sha панели, arch, бумага, h, Y), несовпадение — отказ, а не молчаливый пересчёт.\n")


def versions() -> dict:
    import numpy
    import scipy
    import torch
    return {"torch": torch.__version__, "numpy": numpy.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "python": sys.version.split()[0]}


def series_now() -> dict:
    """sha рядов и входов, из которых пересчитываются числа отчёта (ряды M7, К0, GJR σ² дня t, печатные ряды, панель, кэш 1020 файлов); расхождение — красное."""
    ser = [spec.OUT / f"M7-{m}-{sc}_h{h}.parquet" for m in ("LSTM", "GRU") for sc in ("dev", "full") for h in T.HS]
    ser += [spec.OUT / f"M7-GJRNOW-{sc}.parquet" for sc in ("dev", "full")] + [T.T1 / f"T1-FULL-K0_h{h}.parquet" for h in T.HS]
    ser += [T.SAVED / f"{m}_h{h}.parquet" for m in T.NN for h in T.HS] + [D.FEATURES_DISS]
    out = {frz.rel(p): sha(p) for p in ser}
    out["cache_1020_files"] = hashlib.sha256("".join(p.name + sha(p) for p in sorted((spec.OUT / "cache").glob("*.parquet"))).encode()).hexdigest()
    return out


def extra_now() -> dict:
    """Версии пакетов и params_sha рядов (`spec.params_sha`: без `spec.code_sha()`, он хэширует весь каталог m7 и дрейфует от чужих модулей) — только предупреждения."""
    return {"versions": versions(), "params_sha": {m: spec.params_sha(m, "full") for m in ("LSTM", "GRU")}}


def cmd_freeze(ref: str) -> int:
    """NN_FREEZE.json по толкованию (14): коммит `ref`, sha кода и рядов; существующий файл не перезаписывается."""
    frz.write(FREEZE, frz.build(ref, CODE, series_now(), extra={**extra_now(), "written": datetime.now().isoformat(timespec="seconds")}))
    print(FREEZE)
    return 0


def freeze_check() -> tuple:
    """(красное, предупреждения): красное — расхождение рядов; предупреждения — код, версии пакетов, params_sha."""
    fz = frz.load(FREEZE)
    if fz is None:
        return ["нет NN_FREEZE.json"], []
    red, warn = frz.verify(fz, series_now())
    cur = extra_now()
    warn += [f"{k} изменён после заморозки" for k in ("versions", "params_sha") if fz.get(k) != cur[k]]
    return red, warn


def csv_text(R: dict) -> str:
    rows = [{"window": w, "h": h, "model": m, "n_rows": int(t.loc[m, "n"]), "M17": t.loc[m, "M17"], "D1": t.loc[m, "D1"], "D2": t.loc[m, "D2"]}
            for (w, h), t in R["met"].items() for m in T.MODELS]
    return pd.DataFrame(rows).to_csv(index=False, float_format="%.10f")


def build(R: dict) -> str:
    head = ("# NN_CLOSE — LSTM и GRU: закрытие (Ж-312, лист Р1-C, толкование (12))\n\nСтатус: **исследовательский результат**, не финальный пайплайн; нейросети не обучались, "
            "код `nn.py` и ряды `M7-{LSTM,GRU}-*` не менялись; расчёт — чтение сохранённых рядов, кэша и рядов HAR-J К0 (`T1-FULL-K0`). "
            f"Код `nn_close*` sha {frozen_code_sha()[:12]} (из заморозки); заморозка — `NN_FREEZE.json` (коммит, sha кода и рядов); таблица — `NN_CLOSE_TAB.csv`. Агрегация — `common/m17.py`, `evalq.py`, `stats.py` "
            "(М17 — основная, D1 — рядом; одно определение метрики). Реестр: новых конфигураций нет (ряды зарегистрированы как `M7b.LSTM`, `M7b.GRU`); "
            "константа — контроль, не конфигурация.\n\n")
    return head + "\n".join(f(R) for f in (s1, s2, s3, s4, s5, s6, s7)) + (
        "\n## 8. Что не сделано\n\n- Контроль к2 карточки (перемешанная цель) не считался: листом не запрошен.\n- Время внешних признаков (vix, sp500, brent, gold — закрытие США дня t, "
        "`docs/cikly/k1_n2.md`, Д5) не проверялось.\n- Статистика по 17 бумагам — разд. 3; Холм и MCS по семейству не считались.\n- Независимая проверка этого листа — не выполнялась.\n")


def paths_text(R: dict) -> dict:
    return {MD: build(R), CSV: csv_text(R)}


def main(argv: list) -> int:
    if argv == ["--check-known"]:
        from .nn_close_known import check_known
        return check_known()
    if len(argv) == 2 and argv[0] == "--freeze":
        return cmd_freeze(argv[1])
    if argv not in (["--write"], ["--check"]):
        print("использование: --write | --check | --check-known | --freeze REF (иное — отказ)", file=sys.stderr)
        return 2
    texts = paths_text(compute())
    if argv == ["--check"]:
        bad = [f"{p.name}: не совпадает с пересборкой из рядов" for p, t in texts.items() if not p.exists() or p.read_text() != t]
        red, warn = freeze_check()
        return frz.report(bad + red, warn, "OK: отчёт совпал с пересборкой, ряды заморожены")
    for p, t in texts.items():
        p.write_text(t)
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
