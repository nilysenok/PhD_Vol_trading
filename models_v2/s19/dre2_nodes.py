"""E3 / К4 (`SPEC_E2_E4.md` разд. 3, `"v": "dre2-nodes-1"`): узлы Z1–Z7 на срезе cut — K1, K2/K3, склад, X_w5, e_d, z 2026, cfg8, X1. Статус: DEVELOPMENT (лист E3).

`nodes_at(cut, src, pit)` — замороженные функции Ж-248 импортом, без правки и без записи на диск (запись `nodes/*` — только бегун, шаг 16, № 174):
- `k1` = `hp_har.series(pad_daily(daily, t⁺_ожид))` (не `fwd_cfg8.k1_at`: там зашит LAST_SESSION); строка выпуска — последняя, rv = NaN.
- `k23` = сохранённые строки (`k23.parquet` + `new/k23.parquet`, d ≤ `arch_end_d`) + `nodes/k23.parquet` (d > arch_end_d, d < cut; rv строки — rv пары из `k1`: файл rv не хранит)
  + строка d = cut из `build_k23(cut, src, dates=[cut], t_next=t⁺_ожид)`. Строка `nodes/*` с иным t⁺, чем у пары в `k1` (непредвиденное закрытие), получает t⁺ пары: σ̂² не меняются (разд. 2.3).
- `store`, `xw`, `states`, `tab`, `zmap` — `fwd_store.*`, `fwd_cfg8.make_tab`, `fwd_cfg8.z_maps` (не `inputs_at`: там LAST_SESSION).
- `cfg8` = сохранённые строки + `nodes/cfg8.parquet` + строка d = cut из `build_cfg8(cut, src, inp)` (блок месяца); `x1` = `fwd_x1.run_x1(cfg8, tab, states)[0]` по всем строкам.
Отказ до счёта: `year(t⁺_ожид)` вне И2 (K2/K3), t⁺ в 2027 г. (нет энкодера 2027), версии пакетов ≠ `FREEZE_v2.json`. Отказ до дорогих узлов: дыра в строках `nodes/*` (нет дня — подстановок нет, Д4).
Запуск: `python3 -W ignore -m models_v2.s19.dre2_nodes --check-arx` (сверка на архиве, `dre2_nodes_chk.py`)."""
from __future__ import annotations

import torch  # noqa: F401  (первым: общий OpenMP с xgboost/lightgbm, класс № 152)

import contextlib
import json
import platform
import sys
import time
from dataclasses import dataclass
from importlib import metadata as im
from pathlib import Path

import pandas as pd

from models_v2.s10 import hp_har as HH
from models_v2.s17 import fwd_cfg8 as F8, fwd_k1, fwd_k23 as K23, fwd_store as FS, fwd_x1 as FX, fwd_z as FZ
from models_v2.s19 import dre2_cal as CAL
from models_v2.s19 import dre2_io as IO

V = "dre2-nodes-1"
ROOT = IO.ROOT
M = ROOT / "data/fwd/models"
SAVED = {"k23": (M / "k23.parquet", M / "new/k23.parquet"), "cfg8": (M / "cfg8.parquet", M / "new/cfg8.parquet")}
KEY = {"k23": "date", "cfg8": "d"}
NODES_DIR = ROOT / "data/dre_fwd/nodes"
FREEZE_V2 = ROOT / "docs/otchety/harj_fwd/FREEZE_v2.json"
PKG = ("numpy", "pandas", "scipy", "torch", "xgboost", "lightgbm")


@dataclass
class Nodes:
    """Поля К4 (+ `zmap`: z по seeds и годам). k23, cfg8, x1, k1 — схемы сохранённых файлов; строка выпуска — последняя, rv = NaN."""
    cal: pd.DataFrame
    daily: pd.DataFrame
    k1: pd.DataFrame
    k23: pd.DataFrame
    store: dict
    xw: dict
    states: pd.DataFrame
    tab: pd.DataFrame
    zmap: dict
    cfg8: pd.DataFrame
    x1: pd.DataFrame
    t_plus_exp: pd.Timestamp
    v: str = V


class Sec:
    """Секунды по узлам (`with sec("k23"): ...`)."""

    def __init__(self):
        self.t = {}

    @contextlib.contextmanager
    def __call__(self, name):
        t0 = time.time()
        try:
            yield
        finally:
            self.t[name] = round(time.time() - t0, 2)


def check_versions(path=FREEZE_V2) -> None:
    """E3-OTK3: python, numpy, pandas, scipy, torch, xgboost, lightgbm = `FREEZE_v2.json` `packages`; иначе отказ до счёта."""
    want = json.loads(Path(path).read_text(encoding="utf-8"))["packages"]
    have = {"python": platform.python_version(), **{n: im.version(n) for n in PKG}}
    diff = {n: (v, have.get(n)) for n, v in want.items() if have.get(n) != v}
    if diff or not want:
        raise IO.Refusal("версии пакетов ≠ FREEZE_v2.json (ожидалось, есть): %s" % diff)


def check_years(t_exp: pd.Timestamp) -> None:
    """E3-OTK2: И2 K2/K3 выбирается по году даты цели; энкодер TCN-w5 и z — до 31.12.2026. Подстановки И2 2026 / энкодера 2026 / NaN-z на 2027 нет."""
    i2 = K23.load_i2()
    if t_exp.year not in i2:
        raise IO.Refusal("нет И2 %d для K2/K3 (последний %d): выпуск t⁺ = %s отказан до счёта, подстановки нет" % (t_exp.year, max(i2), t_exp.date()))
    if t_exp >= pd.Timestamp(FZ.YEAR + 1, 1, 1):
        raise IO.Refusal("нет энкодера TCN-w5 %d (есть %d): выпуск t⁺ = %s отказан до счёта, подстановки нет" % (t_exp.year, FZ.YEAR, t_exp.date()))


def arch_end() -> pd.Timestamp:
    """Последняя d сохранённых строк r2 (`new/k23.parquet`): строки d ≤ этой даты берутся из файлов, не пересчитываются (R-ARX)."""
    return pd.Timestamp(pd.read_parquet(SAVED["k23"][1], columns=["date"])["date"].max())


def _days(s) -> set:
    return set(pd.to_datetime(pd.Series(s)).tolist())


def saved_rows(name: str, end_d, cut) -> pd.DataFrame:
    """Сохранённые строки узла (архив + r2) с d ≤ end_d и d < cut: строка d = cut всегда считается заново."""
    df = pd.concat([pd.read_parquet(p) for p in SAVED[name]], ignore_index=True)
    d = df[KEY[name]]
    return df[(d <= end_d) & (d < cut)].reset_index(drop=True)


def rv_of_pairs(df: pd.DataFrame, k1: pd.DataFrame, key: str) -> pd.DataFrame:
    """rv и t⁺ строк из пары (d → target_date, rv) ряда `k1`: файлы `nodes/*` rv не хранят. rv строки = rv цели K1 (правило проверено на всех сохранённых строках)."""
    p = k1.set_index("d")
    out = df.copy()
    out["t_plus"] = p["target_date"].reindex(out[key]).to_numpy("datetime64[ms]")
    out.insert(2, "rv", p["rv"].reindex(out[key]).to_numpy(float))
    return out


def node_rows(name: str, nodes_dir, end_d, cut, k1: pd.DataFrame) -> pd.DataFrame | None:
    """Строки `nodes/<name>.parquet` с end_d < d < cut (дописаны бегуном) + rv из пары; нет файла или строк — None."""
    p, key = Path(nodes_dir) / f"{name}.parquet", KEY[name]
    if not p.is_file():
        return None
    df = pd.read_parquet(p)
    df = df[(df[key] > end_d) & (df[key] < cut)].sort_values(key).reset_index(drop=True)
    return rv_of_pairs(df, k1, key) if len(df) else None


def _no_holes(name: str, have, need, what: str) -> None:
    miss = sorted(_days(need) - _days(have))
    if miss:
        raise IO.Refusal("%s: нет строк за %d дн. (первая %s) — %s; подстановок нет (Д4)" % (name, len(miss), miss[0].date(), what))


def _join(arch: pd.DataFrame, nd, fresh: pd.DataFrame, key: str) -> pd.DataFrame:
    parts = [arch] + ([nd] if nd is not None else []) + [fresh]
    out = pd.concat([p[list(arch.columns)] for p in parts], ignore_index=True).astype(arch.dtypes.to_dict())
    if out[key].duplicated().any() or not out[key].is_monotonic_increasing:
        raise IO.Refusal("%s: дубль или нарушен порядок дат" % key)
    return out


def k23_frame(cut, src, k1: pd.DataFrame, t_exp, nodes_dir, end_d) -> pd.DataFrame:
    """K2/K3: сохранённые строки + `nodes/k23.parquet` + строка d = cut (rv = NaN); дыра между ними — отказ до пересчёта."""
    arch = saved_rows("k23", end_d, cut)
    nd = node_rows("k23", nodes_dir, end_d, cut, k1)
    have = pd.concat([arch["date"]] + ([nd["date"]] if nd is not None else []))
    _no_holes("k23", have, k1.loc[(k1["d"] > end_d) & (k1["d"] < cut), "d"], "дыра между сохранёнными строками и nodes/k23.parquet")
    fresh = K23.build_k23(cut, src, dates=[cut], t_next=t_exp)
    if len(fresh) != 1 or pd.Timestamp(fresh["date"].iloc[0]) != cut or pd.Timestamp(fresh["t_plus"].iloc[0]) != t_exp or fresh["rv"].notna().any():
        raise IO.Refusal("k23: строка выпуска ≠ (d, t⁺_ожид, rv = NaN)")
    return _join(arch, nd, fresh, "date")


def cfg8_frame(cut, src, tab: pd.DataFrame, zmap: dict, t_exp, nodes_dir, end_d) -> pd.DataFrame:
    """cfg8: сохранённые строки + `nodes/cfg8.parquet` + строка d = cut из блока месяца (`build_cfg8`)."""
    arch = saved_rows("cfg8", end_d, cut)
    nd = node_rows("cfg8", nodes_dir, end_d, cut, _k1_of(tab))
    have = pd.concat([arch["d"]] + ([nd["d"]] if nd is not None else []))
    _no_holes("cfg8", have, tab.index[(tab.index > end_d) & (tab.index < cut)], "дыра между сохранёнными строками и nodes/cfg8.parquet")
    blk = F8.build_cfg8(cut, src, inp=dict(tab=tab, zmap=zmap))
    fresh = blk[blk["d"] == cut]
    if len(fresh) != 1 or pd.Timestamp(blk["d"].iloc[-1]) != cut or pd.Timestamp(fresh["t_plus"].iloc[0]) != t_exp or fresh["rv"].notna().any():
        raise IO.Refusal("cfg8: строка выпуска ≠ (d, t⁺_ожид, rv = NaN)")
    return _join(arch, nd, fresh, "d")


def _k1_of(tab: pd.DataFrame) -> pd.DataFrame:
    """Пары (d, target_date, rv) из таблицы cfg8: для rv строк `nodes/cfg8.parquet` (rv цели = `rv_next`)."""
    return pd.DataFrame({"d": tab.index, "target_date": tab["t_plus"].to_numpy("datetime64[ms]"), "rv": tab["rv_next"].to_numpy(float)})


def nodes_at(cut, src, pit, nodes_dir=NODES_DIR, arch_end_d=None, sec: Sec = None) -> Nodes:
    """К4. `cut` — канонический день d (`issue_pair` иначе отказывает); `src` — `Src2` (или `fwd_src.Src` на архиве); `nodes_dir` — каталог дописанных строк бегуна."""
    cut, sec = pd.Timestamp(cut).normalize(), sec or Sec()
    _, t_exp = CAL.issue_pair(cut, src, pit)
    check_versions()
    check_years(t_exp)
    end_d = arch_end() if arch_end_d is None else pd.Timestamp(arch_end_d)
    with sec("daily"):
        cal, daily = CAL.cal_at(cut, src), fwd_k1.build_daily_sber(cut, src)
        k1 = HH.series(F8.pad_daily(daily, t_exp))
    with sec("store"):
        store = FS.build_store(cut, src)
        xw, states = FS.build_xw5(store), FS.build_states(cut, src, store)
    with sec("k23"):
        k23 = k23_frame(cut, src, k1, t_exp, nodes_dir, end_d)
    with sec("tab_z"):
        tab = F8.make_tab(k1, k23, daily)
        zmap = F8.z_maps(tab.index, cut, src, store=store, xw=xw)
    with sec("cfg8"):
        cfg8 = cfg8_frame(cut, src, tab, zmap, t_exp, nodes_dir, end_d)
    with sec("x1"):
        x1 = FX.run_x1(cfg8, tab, states)[0]
    if pd.Timestamp(x1["d"].iloc[-1]) != cut or pd.Timestamp(x1["t_plus"].iloc[-1]) != t_exp or x1["rv"].notna().iloc[-1]:
        raise IO.Refusal("x1: последняя строка ≠ строке выпуска (d, t⁺_ожид, rv = NaN)")
    return Nodes(cal, daily, k1, k23, store, xw, states, tab, zmap, cfg8, x1, t_exp)


def main(argv: list) -> int:
    if "--check-arx" not in argv:
        print("usage: python3 -W ignore -m models_v2.s19.dre2_nodes --check-arx")
        return 2
    from models_v2.s19 import dre2_nodes_chk as CHK
    return CHK.run()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
