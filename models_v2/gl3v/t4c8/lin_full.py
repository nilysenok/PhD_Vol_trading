"""Р6-ARH8, K8-2: ряд C7 LIN h1 на full (шкала О, 2017–2025, ключи full как `t4c7/run_full.py`) — компонента якоря HH цикла 8, не выбор (толкование (70)).

  python3 -W ignore -m models_v2.gl3v.t4c8.lin_full --write   счёт и запись `T4C8H1.LIN.full_h1.parquet` (рядом с рядами C7); отказ до записи при любом расхождении
  python3 -W ignore -m models_v2.gl3v.t4c8.lin_full --check   только чтение: файл против архивной dev-единицы `T4C7H1.unit_h1_O.pkl` (series["LIN"], rfit["LIN"]) и метаданных

Код счёта — `t4c7` без правки: `run_unit.lnf` с рецептом `ladder.recipe(1, "LIN")`, `walk.RSpec(embargo=1)`, процедура R `common/proc_r.py`, оператор S `s_op.py`.
Новое только то, что C7 для full не строил: блоки h1 на full. Склад full (`C1_m10_tables.full.parquet`) держит xW* пустыми, поэтому ROB (xWs) считается здесь тем же
фильтром (`s18.wa_filt`, θ года Y — по сессиям < 01.01.Y), что `t4/c1_m10.filter_states`, но для лет 2017–2025. Сверка до записи: xD, z2, z3 равны складу full, xWs на ≤ 2021 равен складу r2 побитно.
Побитная сверка: на строках архивной dev-единицы (t⁺ ≤ 2021-12-31) ln F и снимки RFit (D ≤ 2021-12-31) обязаны совпасть; допуска нет (класс № 201). Расхождение — отказ до записи с перечнем первых строк.
Запись — только новый файл (`os.link`); повторная запись иным содержимым — отказ; тем же — не нужна. Архив C7 не пишется. Шапка файла: id `T4C8H1.LIN.full`, code_sha, inputs_sha, RFit (json)."""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SER_ID, FILE_NAME = "T4C8H1.LIN.full", "T4C8H1.LIN.full_h1.parquet"
DEV_END = pd.Timestamp("2021-12-31")
LAST_TP = pd.Timestamp("2026-02-27")
HEAD = 8                                                    # сколько первых расхождений в отказе


class Refusal(Exception):
    """Отказ до записи или красная проверка."""


def _paths():
    from models_v2.gl3v.t4c7 import run_in as RI
    return RI.OUT, RI.OUT / FILE_NAME, RI.OUT / "T4C7H1.unit_h1_O.pkl"


# ---------- шапка: sha ----------
def code_sha() -> str:
    """Замыкание: `t4c7` (как `t4c7.reg.code_sha`: пакет без reg, run, run_full, rep*; `common/proc_r*.py`; `t4c2/rule.py`), этот файл и `t4c8/__init__.py`, склад M10 (`c1_m10`, `wa_filt`)."""
    from models_v2.gl3v.t4 import c1_m10 as M
    from models_v2.gl3v.t4c7 import reg
    h = hashlib.sha256(reg.code_sha().encode())
    for p in (Path(__file__), Path(__file__).with_name("__init__.py")):
        h.update(f"{p.name}:{p.read_bytes().hex()}".encode())
    h.update(M.code_sha().encode())
    return h.hexdigest()


def inputs_sha() -> str:
    """sha256 файлов входов: ряды ядра, X, L (PIN), панель, склады M10 full и r2, снимок и единица цикла 5, архивная единица dev C7."""
    from models_v2.gl3v.common import data
    from models_v2.gl3v.t4 import c1_m10 as M
    from models_v2.gl3v.t4c7 import inputs as I, run_in as RI
    rel = sorted({p for s in (I.CORE[1], I.CHAN[1]["X"], I.CHAN[1]["L"]) for p in I._files(s)})
    fl = [I.ROOT / I.R / r for r in rel] + [data.FEATURES_DISS, M.OUT, RI.OUT / "C1_m10_tables.full.parquet", RI.c5_snap(1), RI.c5_unit(1), _paths()[2]]
    return hashlib.sha256("".join(f"{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in fl).encode()).hexdigest()


# ---------- сверка с архивом (чистые функции) ----------
def _hex(x) -> str:
    return float(x).hex() if isinstance(x, (float, np.floating)) else repr(x)


def rfit_canon(df: pd.DataFrame) -> list:
    """Снимки RFit -> строки-кортежи (числа в hex — побитно, NaN = NaN), только D ≤ 2021-12-31."""
    d = df[pd.to_datetime(df["D"]) <= DEV_END]
    cols = ["v", "D", "active", "point", "won", "g1", "g2", "g3", "level_dev", "n_dates", "n_pairs", "params"]
    return [tuple(_hex(r[c]) if c != "D" else pd.Timestamp(r[c]).isoformat() for c in cols) for _, r in d.iterrows()]


def compare_dev(new: pd.DataFrame, arch: pd.DataFrame, new_rfit: pd.DataFrame, arch_rfit: pd.DataFrame) -> list:
    """Замечания (пусто — совпало побитно). new, arch — столбцы date, ticker, lnf; arch — строки архивной dev-единицы."""
    bad = []
    m = arch.merge(new, on=["date", "ticker"], how="left", suffixes=("_a", "_n"))
    if m["lnf_n"].isna().any():
        bad.append(f"строк архива dev нет в full: {int(m['lnf_n'].isna().sum())}")
    a, n = m["lnf_a"].to_numpy(float).view(np.int64), m["lnf_n"].to_numpy(float).view(np.int64)
    diff = np.flatnonzero(a != n)
    if len(diff):
        x = m.iloc[diff[:HEAD]]
        bad.append(f"ln F ≠ архиву на {len(diff)} из {len(m)} строк dev; первые: " + "; ".join(
            f"{r.date.date()} {r.ticker} full={r.lnf_n!r} arch={r.lnf_a!r}" for r in x.itertuples()))
    ca, cn = rfit_canon(arch_rfit), rfit_canon(new_rfit)
    if len(ca) != len(cn):
        bad.append(f"число снимков RFit D ≤ 2021-12-31: архив {len(ca)}, full {len(cn)}")
    wrong = [i for i, (p, q) in enumerate(zip(ca, cn)) if p != q]
    if wrong:
        bad.append(f"RFit ≠ архиву в {len(wrong)} месяцах; первые D: " + ", ".join(ca[i][1][:10] for i in wrong[:HEAD]))
    return bad


# ---------- запись и проверка файла ----------
def _table(df: pd.DataFrame, rfit: pd.DataFrame, meta: dict) -> pa.Table:
    rows = [{k: (v.isoformat() if isinstance(v, pd.Timestamp) else (float(v) if isinstance(v, (float, np.floating)) else (v.item() if hasattr(v, "item") else v)))
             for k, v in r.items()} for r in rfit.to_dict("records")]
    t = pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False)
    md = {**(t.schema.metadata or {}), **{k.encode(): str(v).encode() for k, v in meta.items()}, b"rfit_json": json.dumps(rows).encode()}
    return t.replace_schema_metadata(md)


def read_file(path: Path) -> tuple:
    """-> (серия date, ticker, tp, y, lk, lnf; снимки RFit; метаданные str). Только чтение."""
    t = pq.read_table(path)
    md = {k.decode(): v.decode() for k, v in (t.schema.metadata or {}).items()}
    rf = pd.DataFrame(json.loads(md.pop("rfit_json")))
    rf["D"] = pd.to_datetime(rf["D"])
    return t.to_pandas(), rf, md


def same_content(path: Path, df: pd.DataFrame, rfit: pd.DataFrame, meta: dict) -> bool:
    old, orf, omd = read_file(path)
    if any(omd.get(k) != str(v) for k, v in meta.items()) or len(old) != len(df):
        return False
    for c in df.columns:
        a, b = old[c].to_numpy(), df[c].to_numpy()
        if a.dtype.kind == "f" and not np.array_equal(a.view(np.int64), b.astype(float).view(np.int64)):
            return False
        if a.dtype.kind != "f" and not np.array_equal(a, b):
            return False
    return rfit_canon(orf.assign(D=orf["D"])) == rfit_canon(rfit) and len(orf) == len(rfit)


def write_series(path: Path, df: pd.DataFrame, rfit: pd.DataFrame, meta: dict, arch: pd.DataFrame, arch_rfit: pd.DataFrame) -> str:
    """Сверка dev-части -> отказ до записи; файл есть — иное содержимое отказ; то же — «уже записан»; иначе новый файл (атомарно, без перезаписи)."""
    bad = compare_dev(df[["date", "ticker", "lnf"]], arch, rfit, arch_rfit)
    if bad:
        raise Refusal("dev-часть full ≠ архиву C7 (побитно); запись отказана: " + " | ".join(bad))
    if path.exists():
        if same_content(path, df, rfit, meta):
            return "уже записан, содержимое то же"
        raise FileExistsError(f"{path.name} уже есть с иным содержимым: перезапись отказана")
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    pq.write_table(_table(df, rfit, meta), tmp)
    try:
        os.link(tmp, path)                                  # исключительное создание: существующий файл не затирается
    finally:
        tmp.unlink()
    return "записан"


def check_file(path: Path, arch: pd.DataFrame, arch_rfit: pd.DataFrame, meta: dict, key: pd.DataFrame | None = None) -> list:
    """Замечания (пусто — ок). Ничего не пишет."""
    if not path.exists():
        return [f"нет {path.name}"]
    df, rf, md = read_file(path)
    bad = [f"шапка {k}: {md.get(k)!r} ≠ {v!r}" for k, v in meta.items() if md.get(k) != str(v)]
    if df["tp"].max() > LAST_TP or df["date"].max() > pd.Timestamp("2025-12-31"):
        bad.append("в файле даты за границей full (дата > 2025-12-31 или t⁺ > 2026-02-27)")
    if df.duplicated(["date", "ticker"]).any():
        bad.append("дубли (date, ticker)")
    if key is not None and not (len(key) == len(df) and (key["date"].to_numpy() == df["date"].to_numpy()).all() and (key["ticker"].to_numpy() == df["ticker"].to_numpy()).all()
                                and (key["tp"].to_numpy() == df["tp"].to_numpy()).all()):
        bad.append("ключ файла ≠ ключу full цикла 5 (date, ticker, t⁺)")
    return bad + compare_dev(df[["date", "ticker", "lnf"]], arch, rf, arch_rfit)


# ---------- счёт ----------
def _xws_full(tab: pd.DataFrame, inp: dict) -> np.ndarray:
    """xWs как `c1_m10.filter_states` (θ года Y — по сессиям < 01.01.Y), годы 2017–2025."""
    from models_v2.s18 import wa_filt as WF
    d, xs = pd.DatetimeIndex(tab["date"]), np.full(len(tab), np.nan)
    for Y in range(2017, 2026):
        s_end = int((d < pd.Timestamp(Y, 1, 1)).sum())
        try:
            th, _ = WF.fit(inp["a"], inp["lm"], inp["start"], inp["reset"], s_end)
        except ValueError:
            continue
        stt = WF.static_root(inp["a"], inp["start"], th[3])
        sel = np.asarray(d.year == Y)
        xs[sel] = (stt - tab["lg"].to_numpy())[sel]
    return xs


def store_full() -> pd.DataFrame:
    """ticker, date, xD, z2, z3, xWs на full; сверка со складами до использования."""
    from models_v2.gl3v.common import data
    from models_v2.gl3v.t4 import c1_m10 as M
    parts = []
    for k, t in enumerate(data.TICKERS):
        tab, inp = M.day_table(t, k)
        parts.append(tab.assign(xWs=_xws_full(tab, inp)))
        print("склад full", t, len(tab), flush=True)
    s = pd.concat(parts, ignore_index=True)[["ticker", "date", "xD", "z2", "z3", "xWs"]]
    ref = pd.read_parquet(Path(M.OUT).with_name("C1_m10_tables.full.parquet"), columns=["ticker", "date", "xD", "z2", "z3"])
    old = pd.read_parquet(M.OUT, columns=["ticker", "date", "xWs"])
    j = ref.merge(s, on=["ticker", "date"], how="outer", suffixes=("_f", "_n"), indicator=True)
    if (j["_merge"] != "both").any() or any(not np.array_equal(j[c + "_f"].to_numpy(float), j[c + "_n"].to_numpy(float), equal_nan=True) for c in ("xD", "z2", "z3")):
        raise Refusal("склад full пересчитан не как `C1_m10_tables.full.parquet` (xD, z2, z3)")
    j = old.merge(s, on=["ticker", "date"], how="left", suffixes=("_o", "_n"))
    if not np.array_equal(j["xWs_o"].to_numpy(float), j["xWs_n"].to_numpy(float), equal_nan=True):
        raise Refusal("xWs full на датах ≤ 2021 не равен складу r2 побитно")
    return s


def compute() -> tuple:
    """-> (серия full: date, ticker, tp, y, lk, lnf; снимки RFit; ключ full цикла 5). Код счёта — t4c7, как dev."""
    from models_v2.gl3v.t4c7 import feat_h1 as FE, inputs as I, ladder as LD, run_in as RI, run_unit as RU
    fr = I.frame(1, "full")
    with open(RI.c5_snap(1), "rb") as f:
        key, _ = pickle.load(f)
    key = key[["date", "ticker", "y", "tp"]].reset_index(drop=True)
    RI.check_key(fr, key)
    K = I.keys(I.FULL_END, (1,))
    B = FE.blocks(fr, store_full(), K[["date", "ticker", "rv"]])
    ctx = dict(h=1, rows=RI.rows_of(1, fr, B), f0=fr["lk"].to_numpy(float))
    lnf, snaps = RU.lnf(ctx, "LIN", "LIN", LD.recipe(1, "LIN"))
    out = fr[["date", "ticker", "tp", "y", "lk"]].assign(lnf=lnf).reset_index(drop=True)
    return out, pd.DataFrame(snaps), key


def archive() -> tuple:
    """Архивная dev-единица C7: (date, ticker, lnf), снимки RFit LIN, ключ dev. Только чтение."""
    with open(_paths()[2], "rb") as f:
        u = pickle.load(f)
    a = u["key"][["date", "ticker"]].reset_index(drop=True).assign(lnf=np.asarray(u["series"]["LIN"], float))
    return a, u["rfit"]["LIN"], u


def meta_now() -> dict:
    return dict(id=SER_ID, code_sha=code_sha(), inputs_sha=inputs_sha(), window="full 2017-2025, шкала О, ключи full цикла 5", status="компонента якоря HH, не выбор (70)")


def m17_of(key: pd.DataFrame, lnf: np.ndarray, window: str = "dev") -> dict:
    """М17 окна («dev» или «full», как `t4c4.tabs`; full — 2017–2025, как в C7_FULL.md). Справка, не выбор."""
    from models_v2.gl3v.t4c4 import tabs
    return {"m17": float(tabs.tables(key, {"S": lnf}, window)["m17"]["S"])}


def main(a: list) -> None:
    if a not in (["--write"], ["--check"]):
        raise SystemExit(__doc__)
    _, path, _ = _paths()
    arch, arch_rf, u = archive()
    if a == ["--check"]:
        from models_v2.gl3v.t4c7 import run_in as RI
        with open(RI.c5_snap(1), "rb") as f:
            key = pickle.load(f)[0][["date", "ticker", "y", "tp"]].reset_index(drop=True)
        bad = check_file(path, arch, arch_rf, meta_now(), key)
        if bad:
            raise SystemExit("замечания: " + "; ".join(bad))
        df, _, _ = read_file(path)
        print("ok; строк", len(df), "M17 full LIN h1", m17_of(key, df["lnf"].to_numpy(), "full")["m17"], "M17 dev (из файла)", m17_of(u["key"], arch.merge(df, on=["date", "ticker"], suffixes=("_a", ""))["lnf"].to_numpy())["m17"])
        return
    df, rf, key = compute()
    print(write_series(path, df, rf, meta_now(), arch, arch_rf))
    print("M17 full LIN h1", m17_of(key, df["lnf"].to_numpy(), "full")["m17"], "| M17 dev из full-файла", m17_of(u["key"], arch.merge(df, on=["date", "ticker"], suffixes=("_a", ""))["lnf"].to_numpy())["m17"],
          "| M17 dev архив", u["scores"]["LIN"]["m17"])


if __name__ == "__main__":
    main(sys.argv[1:])
