"""Одноразовая команда `--full` для ЧИСТОЙ S0 h22 (вариант S0-1, без исключения пар IRAO): справочная строка «исходная модель диссертации на чистых признаках», шаги 2017–2025, три зерна.

python3 -m models_v2.gl3v.lgbm_nhtik.s0full --sha | --full --data-root R. Запускает только дирижёр после строки в `docs/plany/lgbm/VOROTA.csv` (candidate = S0-1.CLEAN.h22, status = «разрешено»,
code_sha256 = вывод `--sha`). Порядок: предусловия (до чтения данных и записи: строка разрешения с совпавшим sha, нет замка, нет результата, готов dev-ряд S0 без исключения) → замок (создаётся атомарно
ДО чтения) → чтение (даты ≤ 2026-02-03 при чтении, отложенная выборка не читается) → 27 шагов → запись ряда и результата (М17 full в чтениях А и Б).
Сбой после замка замок оставляет: повтор — только по решению дирижёра. Любой другой аргумент (в т. ч. `--gate`) — отказ rc 2 без чтения. Тесты — на синтетике (`tests/test_gl3v_lgbm_nhtik.py -k full`).
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CAND, LIMIT = "S0-1.CLEAN.h22", pd.Timestamp("2026-02-03")
VOROTA, OUT, DOC = REPO / "docs/plany/lgbm/VOROTA.csv", REPO / "data/regen/gl3v_lgbm/nh/tik/s0full", REPO / "docs/plany/lgbm/nh/tik"
YEARS, SEEDS, H = tuple(range(2017, 2026)), (42, 43, 44), 22
REF = {"печатный S0 h22 full (1 зерно, с утечкой)": 0.8444, "F3 full": 0.928004, "ENS.K full": 0.863762}


class Paths:
    def __init__(self, vorota: Path = VOROTA, out: Path = OUT, doc: Path = DOC):
        self.vorota, self.out, self.doc = Path(vorota), Path(out), Path(doc)
        self.lock, self.series = self.out / "S0.GATE_LOCK", self.out / f"{CAND}.full.parquet"
        self.res_csv, self.res_md = self.doc / "S0_FULL_REZULTAT.csv", self.doc / "S0_FULL_REZULTAT.md"


def code_sha() -> str:
    from models_v2.gl3v.common import data
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_s0 import fit as F
    from models_v2.gl3v.t3 import core, eng
    h = hashlib.sha256()
    for p in (Path(__file__), Path(F.__file__), Path(eng.__file__), Path(core.__file__), Path(data.__file__), Path(panel.__file__)):
        h.update(hashlib.sha256(p.read_bytes()).hexdigest().encode())
    return h.hexdigest()


def permission(path: Path, sha: str) -> list:
    """Причины отказа по VOROTA.csv: нет файла / строки кандидата / статус не «разрешено» / sha не совпал."""
    if not Path(path).exists():
        return [f"нет {Path(path).name}"]
    v = pd.read_csv(path)
    row = v[v["candidate"] == CAND]
    if row.empty:
        return [f"нет строки {CAND} в VOROTA.csv"]
    r = row.iloc[-1]
    return ([] if r["status"] == "разрешено" else ["статус строки не «разрешено»"]) + ([] if r["code_sha256"] == sha else ["code_sha256 строки не равен sha кода (`--sha`)"])


def preconditions(p: Paths, sha: str, dev_ready) -> list:
    bad = permission(p.vorota, sha)
    bad += [f"замок {p.lock.name} уже есть: ворота не повторяются без решения дирижёра"] if p.lock.exists() else []
    bad += [f"результат {p.res_csv.name} уже есть"] if p.res_csv.exists() else []
    bad += [] if dev_ready() else ["нет dev-ряда S0-1 без исключения IRAO (15 шагов; `--s0-fit`)"]
    return bad


def read_full(root, limit: pd.Timestamp = LIMIT) -> tuple:
    """(pr, X, y, names): панель шкалы О S0-1 (mix), строки с датой ≤ limit фильтром при чтении; цели; медиана ≤ 2017-12-31; пары h22."""
    import pyarrow.dataset as ds
    from models_v2.gl3v.common import data
    from models_v2.gl3v.lgbm_h22n import panel as H22P
    from models_v2.gl3v.lgbm_h22a import load
    from models_v2.gl3v.lgbm_s0 import fit as F, pravila as PV
    from models_v2.gl3v.t3 import core

    def rd(rel, cols):
        t = ds.dataset(load.src(root, rel, None)).to_table(columns=cols, filter=ds.field("date") <= limit.to_pydatetime()).to_pandas()
        t["date"] = pd.to_datetime(t["date"])
        if t["date"].max() > limit:
            raise SystemExit(f"отказ: {rel}: дата позже {limit.date()}")
        return t
    _, names = F.columns(root, "S0-1")
    own, ext = PV.split_cols(PV.feature_cols(root))
    df = rd(H22P.DISS_REL, ["date", "ticker", "rv", "close"] + [c for c in names if c in own and c not in ("rv", "close")])
    pit = rd(H22P.PIT_REL, ["date", "ticker"] + [c for c in names if c in ext])
    n = len(df)
    df = df.merge(pit, on=["date", "ticker"], how="inner", validate="one_to_one")
    if len(df) != n:
        raise SystemExit("отказ: features_pit_v3 и features_all не совпадают по ключам")
    df = df[df["ticker"].isin(data.TICKERS)].sort_values(["ticker", "date"]).reset_index(drop=True)
    df = data._add_targets(df)
    data._median_fill(df, [c for c in names if c != "rv"])
    pr = data.pairs(df, H, "O").reset_index(drop=True)
    core.assert_no_harj(names)
    if pr["date"].max() > limit or pr["tp"].max() > limit:
        raise SystemExit(f"отказ: в парах дата или t⁺ позже {limit.date()}")
    return pr, np.nan_to_num(pr[names].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0), np.log(pr["y"].to_numpy(float) + core.EPS), names


def full_step(mat: tuple, Y: int, seed: int, threads: int = 3) -> pd.DataFrame:
    """Шаг Y (P-деление, обучение t⁺ ≤ 31.12.(Y−2), пары IRAO не исключаются; тест — год Y)."""
    import lightgbm as lgb
    from models_v2.gl3v.lgbm_s0 import fit as F
    from models_v2.gl3v.t3 import core, eng
    pr, X, y, _ = mat
    fit, _, test, _ = eng.make_split(pr, Y, F.spec_for(H))
    if pr.loc[fit, "tp"].max() > pd.Timestamp(Y - 2, 12, 31) or np.intersect1d(fit, test).size or pr.loc[test, "tp"].max() > LIMIT:
        raise ValueError(f"шаг {Y}: окно обучения нарушено")
    m = lgb.LGBMRegressor(**F.params(H, seed, Y, threads)).fit(X[fit], y[fit])
    return pr.loc[test, ["date", "ticker", "tp"]].assign(rv=pr.loc[test, "y"].to_numpy(), f=np.clip(np.exp(m.predict(X[test])), core.EPS, None), seed=seed)


def collect(parts: pd.DataFrame) -> dict:
    """М17 full в чтениях А и Б (`lgbm_nhc.m17`, QLIKE из `common`) геометрического среднего зёрен и по зёрнам."""
    from models_v2.gl3v.lgbm_nhc import chtenie
    g = parts.groupby(["date", "ticker"], sort=True).agg(rv=("rv", "first"), tp=("tp", "first"), lf=("f", lambda s: float(np.mean(np.log(s))))).reset_index()
    g["f"] = np.exp(g["lf"])
    res = {f"М17 full {r}": chtenie.m17(g, r, "full")["m17"] for r in ("A", "B")} | {"строк": int(len(g))}
    return res | {f"зерно {s}": chtenie.m17(parts[parts["seed"] == s], "A", "full")["m17"] for s in sorted(parts["seed"].unique())}


def _dev_ready(root) -> bool:
    from models_v2.gl3v.lgbm_nhtik import s0cmd
    try:
        return s0cmd._ready(root, H)
    except OSError:  # неверный data-root: dev-ряд не найден — отказ предусловий, не сбой
        return False


def main(a: list, paths: Paths | None = None, reader=None, stepper=None, dev_ready=None) -> int:
    p = paths or Paths()
    if a == ["--sha"]:
        print(code_sha())
        return 0
    if len(a) != 3 or a[0] != "--full" or a[1] != "--data-root":
        print("использование: --sha | --full --data-root R (одноразово, по строке в VOROTA.csv)")
        return 2
    sha = code_sha()
    bad = preconditions(p, sha, dev_ready or (lambda: _dev_ready(a[2])))
    if bad:
        print("отказ --full (данные не читались, ничего не записано):", *bad, sep="\n  - ")
        return 3
    p.out.mkdir(parents=True, exist_ok=True)
    with open(p.lock, "x") as fh:  # замок ДО чтения данных
        fh.write(f"{CAND} {sha} {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    t0, mat = time.time(), (reader or read_full)(a[2])
    parts = pd.concat([(stepper or full_step)(mat, Y, s) for s in SEEDS for Y in YEARS], ignore_index=True)
    parts.to_parquet(p.series)
    res = collect(parts)
    p.doc.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**res, "кандидат": CAND, "sha": sha, "секунд": round(time.time() - t0)}]).to_csv(p.res_csv, index=False, float_format="%.6f")
    p.res_md.write_text("# S0_FULL_REZULTAT — чистая S0 h22 (S0-1, без исключения IRAO), справочная строка, full 2017–2025\n\n"
                        + "\n".join(f"- {k}: {v:.6f}" if isinstance(v, float) else f"- {k}: {v}" for k, v in res.items()) + "\n\n" + "\n".join(f"- {k}: {v}" for k, v in REF.items())
                        + "\n\nПотолок: одна версия, один счёт, без честной половины; цель 0,850 — для версий LightGBM, S0 — справочно.\n")
    print(f"{CAND}: М17 full А {res['М17 full A']:.6f}, Б {res['М17 full B']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
