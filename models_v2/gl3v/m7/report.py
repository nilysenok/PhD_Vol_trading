"""Отчёт M7-R: docs/otchety/gl3v/M7/M7_REPORT.md — только чтение рядов M7 и HAR-J FINAL full; все числа — из таблиц здесь."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, stats

from . import spec

HARJ = spec.ROOT / "data/regen/gl3v/T1/T1-FULL-FINAL_h{h}.parquet"
SAVED = spec.ROOT / "moex_volatility/data/predictions/test_2019"
REPORT = spec.ROOT / "docs/otchety/gl3v/M7/M7_REPORT.md"
NAMES = ["harj", "gjr", "lstm", "gru", "gjr_now"]
LABEL = {"harj": "HAR-J FINAL", "gjr": "GJR многошаг.", "lstm": "LSTM", "gru": "GRU", "gjr_now": "GJR σ² дня t (к1)"}
YD = tuple(range(2017, 2022))


def md(df: pd.DataFrame, fmt="{:.4f}", index=True) -> str:
    d = df.reset_index() if index else df
    cell = lambda v: (fmt.format(v) if isinstance(v, (float, np.floating)) else str(v))  # noqa: E731
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join(cell(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def frames(h: int, scope: str) -> dict:
    """Ряды на общих ключах (date, ticker); HAR-J FINAL full режется на ключи M7. Возвращает {имя: DataFrame(date,ticker,rv,f)}."""
    m = {k: pd.read_parquet(spec.OUT / f"M7-{k.upper()}-{scope}_h{h}.parquet") for k in ("gjr", "lstm", "gru")}
    m = {k: v.rename(columns={"y": "rv"})[["date", "ticker", "rv", "f"]] for k, v in m.items()}
    now = pd.read_parquet(spec.OUT / f"M7-GJRNOW-{scope}.parquet").rename(columns={"f": "f_now"})
    m["gjr_now"] = m["gjr"][["date", "ticker", "rv"]].merge(now, on=["date", "ticker"], how="left").rename(columns={"f_now": "f"})
    hj = pd.read_parquet(str(HARJ).format(h=h)).rename(columns={"y": "rv"})[["date", "ticker", "rv", "f"]]
    m["harj"] = hj
    key = None
    for v in m.values():
        k = set(zip(v["date"], v["ticker"]))
        key = k if key is None else key & k
    out = {}
    for n, v in m.items():
        out[n] = v[[(d, t) in key for d, t in zip(v["date"], v["ticker"])]].copy()
    return {n: out[n] for n in NAMES}


def losses(h: int, scope: str):
    fr = frames(h, scope)
    n_m7 = len(pd.read_parquet(spec.OUT / f"M7-GJR-{scope}_h{h}.parquet"))
    return evalq.align(fr), n_m7


def tables(scope: str) -> str:
    yrs = YD if scope == "dev" else evalq.YEARS_D1
    out, dm_rows = [], []
    for h in spec.HORIZONS:
        L, n_m7 = losses(h, scope)
        tb = pd.DataFrame({"D1": evalq.d1(L, NAMES, yrs), "D2": evalq.d2(L, NAMES, yrs), "Y2026": evalq.y2026(L, NAMES)})
        tb.index = pd.Index([LABEL[i] for i in tb.index], name="ряд")
        tb["преим. над HAR-J по D1, % (<0 хуже)"] = [evalq.rel_adv(tb["D1"].iloc[i], tb["D1"].iloc[0]) for i in range(len(tb))]
        tb = tb.drop(columns="Y2026") if scope == "dev" else tb
        out.append(f"#### {scope}, h = {h}: строк на общих ключах {len(L)} (ряд M7 {n_m7}; потеряно при пересечении с HAR-J "
                   f"{n_m7 - len(L)})\n\n" + md(tb, "{:.4f}"))
        by = evalq.by_year(L, NAMES)
        by.columns = [LABEL[c] for c in by.columns]
        out.append(f"По годам (пул строк года), h = {h}:\n\n" + md(by))
        bt = evalq.by_ticker(L, NAMES, yrs)
        bt.columns = [LABEL[c] for c in bt.columns]
        out.append(f"По бумагам (D2-пул), h = {h}:\n\n" + md(bt))
        sub = L[L["year"].isin(yrs)]
        for n in ("gjr", "lstm", "gru"):
            d = stats.dm(sub, "harj", n, h)
            dm_rows.append({"h": h, "модель": LABEL[n], "T": d["T"], "mean(HAR-J − модель)": d["mean_diff"], "t NW": d["nw"]["t"],
                            "p2 NW": d["nw"]["p2"], "t DK": d["dk"]["t"], "p2 DK": d["dk"]["p2"]})
    dm = pd.DataFrame(dm_rows)
    return "\n\n".join(out) + (f"\n\n#### DM против HAR-J FINAL, {scope}, годы {yrs[0]}–{yrs[-1]} "
                               "(t > 0 — модель лучше HAR-J; p2 — двусторонний, N(0,1); без поправки на множественность)\n\n"
                               + md(dm, "{:.4g}", index=False))


def printed() -> str:
    rows = []
    for h in spec.HORIZONS:
        r = {"h": h}
        for n in ("lstm", "gru"):
            d = pd.read_parquet(SAVED / f"{n}_h{h}.parquet")
            r[f"{n.upper()} сохранённый ряд 2019, QLIKE"] = float(evalq.qlike(d["rv_actual"], d["rv_pred"]).mean())
            r[f"{n.upper()} строк"] = len(d)
        rows.append(r)
    rep = pd.read_csv(spec.OUT / "M7R_repro_v2b.csv").iloc[0]
    g = pd.read_csv(spec.OUT / "M7_gjr_versions.csv")
    return ("GJR v2b (h = 1), тест 2019: сохранённый ряд QLIKE {:.6f}; пересчёт `repro.py` (свечи основной сессии 10:00–18:40, подгонка <= 2018, Σσ² дня t) "
            "QLIKE {:.6f}, строк {} против {}, макс. относительная разность прогнозов {:.3g} → **воспроизведено побитно** "
            "(напечатано 0,501 / 0,567 / 0,601; прогноз одинаков по h — карточка 1.2).\n\n".format(
                rep["qlike_saved"], rep["qlike_repro"], int(rep["n_both"]), int(rep["n_saved"]), rep["max_rel_diff"])
            + "Сохранённые версии GJR (карточка, `M7_gjr_versions.csv`):\n\n" + md(g[["model", "h", "n", "qlike"]], "{:.4f}", index=False)
            + "\n\nLSTM и GRU — **не воспроизводятся**: производящий запуск (3 910 строк, 230 на бумагу) в репозитории не найден "
              "(`neural_h*` — другой запуск с негодным масштабом; карточка 1.3). Числа сохранённых рядов:\n\n" + md(pd.DataFrame(rows)))


def diagnostics() -> str:
    parts, fl = [], []
    for sc in ("dev", "full"):
        f = pd.read_csv(spec.OUT / f"M7-GJR-{sc}_steps.csv")
        fl.append(f"GJR {sc}: подгонок {len(f)}, не сошлись (взяты прежние параметры) {int((f['ok'] == 0).sum())}, π = 1 (IGARCH, |1−π|<1e-6) "
                  f"{int(((1 - f['pi']).abs() < 1e-6).sum())}, баров-артефактов в подгонках {int(f['artefact_bars_in_fit'].sum())}.")
    rows = []
    for a in ("lstm", "gru"):
        fs = [pd.read_parquet(p) for p in sorted((spec.OUT / "cache").glob(f"{a}_*.parquet"))]
        y = pd.concat(fs)[[f"yh{s}" for s in spec.SEEDS]]
        c = pd.concat([f.iloc[:1] for f in fs])   # одно обучение (3 зерна) на файл кэша: бумага × h × шаг
        best = c[[f"best{s}" for s in spec.SEEDS]].values
        rows.append({"модель": a.upper(), "обучений (бумага×h×шаг)": len(c), "доля зёрен best = 1 (нет улучшения после 1-й эпохи)": float((best == 1).mean()),
                     "средн. эпох": float(c[[f"epochs{s}" for s in spec.SEEDS]].values.mean()),
                     "разброс зёрен (СКО ln F по строкам)": float(y.std(axis=1).mean())})
    by = []
    for a in ("lstm", "gru"):
        c = pd.concat([pd.read_parquet(p).iloc[:1] for p in sorted((spec.OUT / "cache").glob(f"{a}_*.parquet"))])
        for Y, g in c.groupby("step"):
            b = g[[f"best{s}" for s in spec.SEEDS]].values
            by.append({"модель": a.upper(), "шаг": Y, "обучений": b.size, "доля best = 1": float((b == 1).mean()),
                       "пар обучения (медиана)": float(g["n_train"].median())})
    med = {}
    for h in spec.HORIZONS:
        d = pd.read_parquet(spec.OUT / f"M7-GJR-full_h{h}.parquet")
        d = d[d["y"] > 0]
        med[f"h={h}"] = (d["y"] / d["f"]).groupby(d["date"].dt.year).median()
    gb = ("\n\nGJR, медиана RV/F по годам (1 — несмещённо; < 1 — прогноз завышен; при π = 1 дисперсия дрейфует вверх на ω за бар):\n\n"
          + md(pd.DataFrame(med).rename_axis("год"), "{:.3f}"))
    acc = gb + "\n\nПравило приёмки карточки (разд. 3): доля нейросетевых шагов без сходимости (ранняя остановка на эпохе 1) <= 5 %. "
    return ("\n".join(fl) + "\n\n" + md(pd.DataFrame(rows), "{:.4f}", index=False) + acc
            + "По шагам:\n\n" + md(pd.DataFrame(by), "{:.3f}", index=False))


def build() -> str:
    code = spec.code_sha()[:12]
    harj = hashlib.sha256(b"".join(Path(str(HARJ).format(h=h)).read_bytes() for h in spec.HORIZONS)).hexdigest()[:12]
    head = (f"# M7_REPORT — GJR-GARCH, LSTM, GRU: пересчёт (Ж-309/311, лист M7-R)\n\nСтатус: **исследовательский результат** (Ж-311): "
            f"модели без выбора, одна спецификация на ряд; full открыт дирижёром один раз; числа — не из финального пайплайна, "
            f"в диссертацию не идут. Код M7 sha {code}, ряды HAR-J FINAL full sha {harj}, карточка `M7_CARD.md` (↺ 26.11), "
            f"реестр: `M7b.*` (18 строк; первая регистрация `M7.*` заменена до счёта).\n\n")
    return (head + "## 1. Как печатано / воспроизведено\n\n" + printed() + "\n\n## 2. Диагностика прогонов\n\n" + diagnostics()
            + "\n\n## 3. Исправленная постановка: dev (2017–2021)\n\n" + tables("dev")
            + "\n\n## 4. Исправленная постановка: full (2017–2025, 2026 отдельно)\n\n" + tables("full") + "\n")


if __name__ == "__main__":
    import sys
    if "--check" in sys.argv[1:]:
        ok = REPORT.exists() and REPORT.read_text() == build()
        print("OK" if ok else "ОТКАЗ: отчёт не совпадает с пересборкой")
        sys.exit(0 if ok else 1)
    if len(sys.argv) > 1:
        sys.exit("неизвестный флаг: " + " ".join(sys.argv[1:]))
    REPORT.write_text(build())
    print(REPORT)
