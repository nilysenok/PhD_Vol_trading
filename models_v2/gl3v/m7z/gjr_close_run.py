"""Бегун GJR-закрытия (Ж-312 Р1-B): register (до счёта) · main --scope dev|full · diag · freeze.

python3 -m models_v2.gl3v.m7z.gjr_close_run register
python3 -m models_v2.gl3v.m7z.gjr_close_run main --scope dev|full      # 5 процессов, по одному потоку
python3 -m models_v2.gl3v.m7z.gjr_close_run diag                        # «как печатано» и «без бара IRAO», scope full
python3 -m models_v2.gl3v.m7z.gjr_close_run freeze                    # GJR_FREEZE.json
Отчёт и проверка — `gjr_close.py --write | --check`.
"""
from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_k] = "1"

import argparse  # noqa: E402
import ast  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from models_v2.gl3v.common import data as D  # noqa: E402
from models_v2.gl3v.common import evalq, reestr  # noqa: E402

from . import gjr_close_diag as DG  # noqa: E402
from . import gjr_close_fit as F  # noqa: E402
from ..m7 import spec  # noqa: E402

HERE = Path(__file__).resolve()
OUT = spec.OUT
DOC = spec.ROOT / "docs/otchety/gl3v/M7"
CARD = DOC / "GJR_CLOSE.md"
FREEZE = DOC / "GJR_FREEZE.json"
IDS = {("main", "dev"): "M7z.GJRS.dev", ("main", "full"): "M7z.GJRS.full", ("print", "full"): "M7z.GJRS.print.full",
       ("noirao", "full"): "M7z.GJRS.noirao.full"}
NOTE = "Ж-312 Р1-F3 (перенос в m7z, толкование (13)): закрытие GJR (прогноз вперёд + сезонность + проверка сходимости); исследовательский результат; диагностики — не кандидаты"
CALC_FILES = ("gjr_close_fit.py", "gjr_close_diag.py", "gjr_close_run.py")


def closure(files) -> list:
    """Транзитивное замыкание файлов по импортам внутри `models_v2/gl3v` (отсортированные пути)."""
    root, seen, todo = spec.ROOT, set(), [Path(f).resolve() for f in files]
    while todo:
        f = todo.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in (x for x in ast.walk(ast.parse(f.read_text())) if isinstance(x, ast.ImportFrom)):
            base = f.parent
            for _ in range((n.level or 1) - 1):
                base = base.parent
            pkg = (base if n.level else root) / Path(*(n.module or "").split("."))   # `from ..m7 import x` -> m7/x.py
            cand = [pkg / f"{a.name}.py" for a in n.names] + ([pkg.parent / f"{pkg.name}.py"] if n.module else [])
            todo += [c.resolve() for c in cand if c.exists() and "models_v2/gl3v" in str(c)]
    return sorted(seen)


def file_sha(f) -> str:
    """sha256 одного файла (ряды, карточка, файлы заморозки: манифесты записаны этой функцией)."""
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def sha_of_v1(files) -> str:
    """Прежний хэш набора файлов: содержимое подряд, без имён и границ. Только для ключей, записанных до Р3-M7F2
    (`calc_sha` в реестре и в кэшах рядов: реестр только дополняется); см. `HASH_VER`."""
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()


HASH_VER = 2   # в манифесте нет поля `hash_ver` — версия 1 (`sha_of_v1`)


def sha_of(files) -> str:
    """Хэш набора файлов версии 2: для каждого файла имя, длина, содержимое (перенос строки между файлами меняет хэш)."""
    h = hashlib.sha256()
    for f in files:
        b, n = Path(f).read_bytes(), Path(f).name.encode()
        h.update(len(n).to_bytes(8, "big") + n + len(b).to_bytes(8, "big") + b)
    return h.hexdigest()


def sha_by_ver(files, ver: int = 1) -> str:
    """Хэш набора файлов по версии манифеста (`doc.get("hash_ver", 1)`)."""
    return sha_of(files) if ver >= 2 else sha_of_v1(files)


def calc_sha() -> str:
    """sha кода, влияющего на ряды (замыкание модулей счёта; отчёт и тесты не входят)."""
    return sha_of_v1(closure([HERE.parent / n for n in CALC_FILES]))


def params(kind: str, scope: str) -> dict:
    base = {"kind": kind, "scope": scope, "scale": "O", "steps": F.STEPS[scope], "window": "expanding", "pairs": "t+ <= 31.12.(Y-1)"}
    if kind == "main":
        return {**base, "bars": "bars_10m_full, все бары, первый бар даты = слот G", "artefact_bp": 20000, "min_slot_obs": F.MIN_SLOT_OBS,
                "slot_share": F.SLOT_SHARE, "b_par": F.B_PAR, "pi_max": F.PI_MAX, "omega_rel": F.OMEGA_REL, "moved": F.MOVED,
                "starts": F.STARTS, "fallback": "последний допустимый шаг бумаги; нет — строк нет",
                "forecast": "sum_k s_k E sigma2_{N+(h-1)K+k}, K = типовые слоты года Y-1"}
    return {**base, "source": "moex_discovery candles_10m, 10:00-18:40", "fit": "arch default, flag not checked",
            "forecast": "sum of bar variances of day t (same for all h)", "noirao": kind == "noirao"}


def params_sha(kind: str, scope: str) -> str:
    card = hashlib.sha256(CARD.read_bytes()).hexdigest()
    return hashlib.sha256((card + json.dumps(params(kind, scope), sort_keys=True, default=str)).encode()).hexdigest()


def register() -> None:
    for (kind, scope), sid in IDS.items():
        for h in spec.HORIZONS:
            reestr.register(sid, "M7", "c1", scope, calc_sha(), params_sha(kind, scope), note=NOTE, h=h)


def guard(kind: str, scope: str) -> None:
    """Счёт запрещён без регистрации на все h и при несовпадении code_sha/params_sha с реестром."""
    sid = IDS[(kind, scope)]
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["id"] == sid]
    if {r["h"] for r in rows} != {str(h) for h in spec.HORIZONS}:
        raise SystemExit(f"{sid}: не зарегистрирован на все h — счёт запрещён")
    if any(r["code_sha"] != calc_sha() or r["params_sha"] != params_sha(kind, scope) for r in rows):
        raise SystemExit(f"{sid}: code_sha или params_sha реестра != текущим")


def d1_dev(fr: pd.DataFrame) -> float:
    L = evalq.align({"x": fr[["date", "ticker"]].assign(rv=fr["y"], f=fr["f"])})
    return float(evalq.d1(L, ["x"], years=tuple(range(2017, 2022))).iloc[0])


def finish(kind: str, scope: str, h: int, fr: pd.DataFrame, panel: pd.DataFrame, none_cells: set) -> pd.DataFrame:
    """Ряд на ключах пар панели (годы шагов); пропуск прогноза допустим только в ячейке (бумага, год) со status = none."""
    pr = D.pairs(panel, h)
    pr = pr[pr["date"].dt.year.isin(F.STEPS[scope])][["date", "ticker", "y", "tp"]].rename(columns={"tp": "t_plus"})
    out = pr.merge(fr[["date", "ticker", "step", "f"]], on=["date", "ticker"], how="left", validate="one_to_one")
    miss = out["f"].isna()
    unexpected = [(t, d.year) for t, d in zip(out.loc[miss, "ticker"], out.loc[miss, "date"]) if (t, d.year) not in none_cells]
    if unexpected or not (out.loc[~miss, "f"] > 0).all():
        raise SystemExit(f"{kind} {scope} h={h}: нет прогноза вне ячеек status=none ({len(unexpected)}) или f <= 0")
    out = out[~miss].sort_values(["ticker", "date"]).reset_index(drop=True)
    out["step"] = out["step"].astype(int)
    out.to_parquet(OUT / f"M7-GJRZ-{scope}_h{h}.parquet" if kind == "main" else OUT / f"M7-GJRZD-{kind}-{scope}_h{h}.parquet", index=False)
    try:
        reestr.record(IDS[(kind, scope)], d1_dev(out), h=h)
    except reestr.RegistryError as e:
        print("реестр:", e)
    return out


def _main_ticker(a):
    tk, scope = a
    b, rows, flags, last = F.load(tk, scope), [], [], None
    for Y in F.STEPS[scope]:
        out, flag, last = F.step_rows(b, tk, Y, last)
        flags.append(flag)
        if out is not None:
            rows.append(out)
    return tk, pd.concat(rows), pd.DataFrame(flags)


def _diag_ticker(tk):
    d = DG.load(tk)
    pr, no, flags = [], [], []
    for Y in F.STEPS["full"]:
        a, b, bad = DG.step_pair(d, tk, Y)
        pr.append(a)
        no.append(b)
        flags.append({"ticker": tk, "step": Y, "bar_in_fit": int(bad)})
    return tk, pd.concat(pr), pd.concat(no), pd.DataFrame(flags)


def run_main(scope: str) -> None:
    guard("main", scope)
    with Pool(5) as pool:
        res = []
        for tk, rows, flags in pool.imap_unordered(_main_ticker, [(t, scope) for t in D.TICKERS]):
            print("GJRS", scope, tk, flush=True)
            res.append((rows, flags))
    fl = pd.concat([f for _, f in res]).sort_values(["ticker", "step"]).reset_index(drop=True)
    fl.to_csv(OUT / f"M7-GJRZ-{scope}_steps.csv", index=False)
    none = {(r.ticker, int(r.step)) for r in fl.itertuples() if r.status == "none"}
    allr, panel = pd.concat([r for r, _ in res]), D.load(scope)
    for h in spec.HORIZONS:
        out = finish("main", scope, h, allr.rename(columns={f"f{h}": "f"}), panel, none)
        print("GJRS", scope, h, len(out), "D1 dev", round(d1_dev(out), 5), flush=True)


def run_diag() -> None:
    for k in ("print", "noirao"):
        guard(k, "full")
    with Pool(5) as pool:
        res = [r for r in pool.imap_unordered(_diag_ticker, D.TICKERS)]
    pd.concat([r[3] for r in res]).sort_values(["ticker", "step"]).to_csv(OUT / "M7-GJRZD-full_steps.csv", index=False)
    panel = D.load("full")
    for kind, ix in (("print", 1), ("noirao", 2)):
        fr = pd.concat([r[ix] for r in res])
        for h in spec.HORIZONS:
            out = finish(kind, "full", h, fr, panel, set())
            print(kind, h, len(out), "D1 dev", round(d1_dev(out), 5), flush=True)


def series_files() -> list:
    return sorted(OUT.glob("M7-GJRZ-*")) + sorted(OUT.glob("M7-GJRZD-*"))


def freeze() -> None:
    import arch
    import numpy
    code = closure([HERE.parent / n for n in CALC_FILES] + [HERE.parent / "gjr_close.py"])
    doc = {"calc_sha": calc_sha(), "code_sha": sha_of(code), "hash_ver": HASH_VER, "code_files": {str(f.relative_to(spec.ROOT)): file_sha(f) for f in code},
           "arch": arch.__version__, "numpy": numpy.__version__, "card_sha": file_sha(CARD),
           "series": {f.name: file_sha(f) for f in series_files()}, "ids": sorted(IDS.values())}
    if FREEZE.exists():
        raise SystemExit("GJR_FREEZE.json уже есть: заморозка не перезаписывается")
    FREEZE.write_text(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["register", "main", "diag", "freeze"])
    ap.add_argument("--scope", default="dev", choices=["dev", "full"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    {"register": register, "diag": run_diag, "freeze": freeze}.get(a.cmd, lambda: run_main(a.scope))()
    return 0


if __name__ == "__main__":
    sys.exit(main())
