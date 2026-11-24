"""AB (Ж-308; `docs/otchety/harj_struct/DRE/AB/CARD.md` разд. 2–5, 11 К-А2): путь выпуска пилота «сила z1 в W9 × сила DRe в RG», ряды AB-j, AB-a, AB-b, AB-c.
Статус: разведочный пилот на изученной истории (2198 дат t⁺, 24.02.2022 входит); гипотеза после результата UE (Ж-307), RG выбран после просмотра Ж-304; не подтверждение.
Модель и оптимизатор — `dab_core` (не меняется). Здесь: помесячный проход, сборка рядов с ветками-копиями RG, загрузка, сторож регистрации, запись, проверка.
Не импортирует `dab_syn*`, `dab_eval*`, `dab_doc`, `due_*`, `drg_syn*`, `drg_eval*`, `dre_dx*`, `dre_orc*`.
Публичное API (всё на массивах; одни и те же функции для `--run` и синтетики):
- `setup() -> Ms` (месяцы ядра: `dab_core.months(*frames())`, rv не читается);
- `walk(Ms, rv, top, kind, pool=None, x_of=None) -> [(a0, b0, res)]` — помесячно, kind ∈ j|a|b|c; пул t⁺ ≤ D (иначе отказ); `x_of(kind, pr) -> x` и `pool(k) -> P` — подмены только для проверок;
- `assemble(Ms, parts, top, kind) -> DataFrame` — ветки: строка вне S, неактивный месяц, оценка (0, 0) → RG копией (`np.where`, не умножение на e⁰);
- `build(d, tp, rv, Ms, top=None, kinds=IDS, x_of=None, pool=None, ref=None) -> {id: DataFrame(COLS)}` — метка `drg_rule.labels(d, tp, rv)["top"]`; ref (W9, DRe, RG) — сверка F(0, 0) = RG до счёта;
- `series_bad(fr, ref)`, `real_bad(fr, Ms)`; `Paths(root)`, `load(ps)`, `require(ps)`, `run(root, data, store, Ms)`, `check(root, data, Ms)`; CLI: python3 -W ignore -m models_v2.s18.dab_rule --run | --check."""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import dab_core as C
from models_v2.s18 import drg_rule as GR

V, KEY, N_D, N_REG, NW_REG = "dab-series-1", "S.AB.registered", 2198, 1105, 3967
IDS = ("AB-j", "AB-a", "AB-b", "AB-c")
KIND = dict(zip(IDS, "jabc"))
COLS = ("d", "t_plus", "rv", "F", "RG", "W9", "DRe", "F_A", "top", "lnW", "lnM", "a_hat", "b_hat", "c_hat", "omega_a", "omega_b", "omega_c",
        "n_pool", "n_inf", "active", "refit", "start", "f_opt", "kkt", "src")
ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "rck": ("data/regen/harj_struct/R/rck.parquet", "97d6fff21834f09ef49a1fb92a396f2abc4a588979ca5e474d9daed65a51eb81"),
    "W9": ("data/regen/harj_struct/W9/X/W9-U1n.parquet", "4e62699af63a764038a6659007b06ba20f4f5b9a95138272fb9bc4254eb42313"),
    "W8U": ("data/regen/harj_struct/W8/U/W8-U1.parquet", "2a37fcb4e6af0bc1c0292cfc78fa6f65949a9deeb8e72750d2ffb83726e2497b"),
    "W1A": ("data/regen/harj_struct/W1/A/W1-A1.parquet", "6dc5a72b6c9ac0bd64b507dcdfdd1e1f51100ba8c383139ace6bf8e6b5a82c65"),
    "W6Q2": ("data/regen/harj_struct/W6/Q/W6-Q2.parquet", "7f744becc09cf13ddad4e85908d4d66dab24bfd72fa8b2bf35fdfe112eb19e87"),
    "wk": ("data/regen/harj_struct/W3/K/store/wk_store.npz", "d377b46b168f986cecde321e186ef94622db3cb7119840621d7e678f1b5e9ae3"),
    "wdr": ("data/regen/harj_struct/W15/DR/store/wdr_store.npz", "808ed3874bf299585824b4cf155909dea44346f5c21c59421c0b0d1be04dc734"),
    "DRe": ("data/regen/harj_struct/W15/DR/W15-DRe.parquet", "dcc859704b29308d52bb50a19c1118947a5de47d3357dcdb2a12486a139c4b48"),
    "RGe": ("data/regen/harj_struct/DRE/RG/RG-e.parquet", "f841590be69677387fb20ed69c07baa554f4568366299ea8537fd782802de79e"),
}
RG_DOC = ("docs/otchety/harj_struct/DRE/RG/RG_SERIES.json", "4be4a1a8d84c7380bc41b1096b2c0b48a7f5dd806cf8dd01de030df9f91bf972")
sha, _ns, _beq = GR.sha, GR._ns, GR._beq
SIG0 = 0.5


class Paths:
    def __init__(self, root=None):
        r = self.root = Path(root or os.environ.get("W1_ROOT") or ROOT)
        self.ckpt, self.trials = r / "docs/otchety/harj_x1/CHECKPOINT.json", r / "docs/otchety/harj_x1/ALL_TRIALS.csv"
        self.doc, self.out = r / "docs/otchety/harj_struct/DRE/AB", r / "data/regen/harj_struct/DRE/AB"
        self.reg, self.admit, self.passport = self.doc / "REG.json", self.doc / "ADMIT.json", self.doc / "AB_SERIES.json"
        self.inp, self.rgdoc = {k: r / v[0] for k, v in INPUTS.items()}, r / RG_DOC[0]
        self.series = {i: self.out / (i + ".parquet") for i in IDS}


def _feq(a, b) -> bool:
    """Побитно, NaN на тех же местах (полезная нагрузка NaN не сравнивается)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return False
    if a.dtype.kind != "f" and b.dtype.kind != "f":
        return _beq(a, b)
    a, b = a.astype(np.float64), b.astype(np.float64)
    na, nb = np.isnan(a), np.isnan(b)
    return bool(np.array_equal(na, nb) and _beq(a[~na], b[~nb]))


def setup() -> list:
    return C.months(*C.frames())


def _xabc(kind: str, x) -> tuple:
    x = np.asarray(x, np.float64)
    return {"j": (x[0], x[-1], 0.0), "a": (x[0], 0.0, 0.0), "b": (0.0, x[0], 0.0), "c": (0.0, 0.0, x[0])}[kind]


def _pool(Ms: list, k: int, pool) -> tuple:
    """(Ms', P): подмена пула месяца k (только проверки); сторож t⁺ ≤ D действует и на подмену."""
    mo, c = Ms[k], Ms[0]["ctx"]
    if pool is None:
        return Ms, mo["P"]
    P = np.asarray(pool(k), int)
    if len(P) and c["tp"][P].max() > c["d"][mo["a0"]]:
        raise SystemExit("пул содержит пару с t⁺ > D — отказ")
    return Ms[:k] + [dict(mo, P=P)] + Ms[k + 1:], P


def _fit_one(kind: str, pr: dict, x_of) -> dict:
    if x_of is None:
        return C.fit(kind, pr)
    x = np.asarray(x_of(kind, pr), np.float64)
    return dict(x=x, start=-1, f=C.objective(kind, x, pr)[0], kkt="x_of")


def walk(Ms: list, rv, top, kind: str, pool=None, x_of=None) -> list:
    """Помесячно: месяц активен при |P| ≥ 630 и n_inf ≥ 630 (и есть коэффициенты W9); активный — `dab_core.fit`; прочие — (0, 0)."""
    rv, top, c, out = np.asarray(rv, np.float64), np.asarray(top, bool), Ms[0]["ctx"], []
    for k, mo in enumerate(Ms):
        M2, P = _pool(Ms, k, pool)
        n_inf = int(c["inf"][P].sum())
        act = bool(mo["W"] is not None and len(P) >= C.MIN_POOL and n_inf >= C.MIN_POOL)
        res = dict(active=act, n_pool=len(P), n_inf=n_inf, refit=c["d"][mo["a0"]], a=0.0, b=0.0, c=0.0, om=(np.nan,) * 3, start=-1, f=np.nan, kkt="-")
        if act:
            pr = C.problem(M2, k, rv, top)
            fit = _fit_one(kind, pr, x_of)
            res.update(zip("abc", _xabc(kind, fit["x"])), om=pr["om"], start=int(fit["start"]), f=float(fit["f"]), kkt=str(fit["kkt"]))
        out.append((mo["a0"], mo["b0"], res))
    return out


def _spread(parts: list, key, dtype=None) -> np.ndarray:
    return np.concatenate([np.full(b - a, key(r), dtype=dtype) for a, b, r in parts])


def assemble(Ms: list, parts: list, top, kind: str) -> pd.DataFrame:
    c, top = Ms[0]["ctx"], np.asarray(top, bool)
    n = c["n"]
    if not parts or parts[0][0] != 0 or parts[-1][1] != n or any(p[1] != q[0] for p, q in zip(parts, parts[1:])) or len(parts) != len(Ms):
        raise SystemExit("assemble: месяцы не покрывают строки 0…n подряд — отказ")
    if any(r["active"] and not Ms[k]["act"] for k, (_, _, r) in enumerate(parts)):
        raise SystemExit("assemble: месяц активен в проходе, но не в ядре — отказ")
    sp = lambda key, dt_=None: _spread(parts, lambda r: r[key], dt_)                    # noqa: E731
    a, b, cc, act = sp("a", np.float64), sp("b", np.float64), sp("c", np.float64), sp("active", bool)
    base = C.path(Ms, top)
    ab = {k: (r["a"], r["b"]) for k, (_, _, r) in enumerate(parts) if r["active"]} if kind != "c" else {}
    p = C.path(Ms, top, ab)
    S = act & c["inf"]
    upd = S & (cc != 0) if kind == "c" else S & ((a != 0) | (b != 0))
    RG = base["F"]
    F = np.where(upd, RG * np.exp(cc), RG) if kind == "c" else np.where(upd, p["F"], RG)
    om = lambda i: _spread(parts, lambda r: r["om"][i], np.float64)                      # noqa: E731
    return pd.DataFrame({"F": F, "RG": RG, "W9": base["W"], "DRe": base["DRe"], "F_A": c["FA"], "top": top, "lnW": p["lnW"], "lnM": p["lnM"],
                         "a_hat": a, "b_hat": b, "c_hat": cc, "omega_a": om(0), "omega_b": om(1), "omega_c": om(2), "n_pool": sp("n_pool", np.int64),
                         "n_inf": sp("n_inf", np.int64), "active": act, "refit": sp("refit", "datetime64[ns]"), "start": sp("start", np.int64),
                         "f_opt": sp("f", np.float64), "kkt": sp("kkt", object), "src": np.where(upd, "AB", "RG").astype(object)})


def _ref_bad(Ms: list, top, ref: dict) -> list:
    """F(0, 0) = RG, W(0) = W9, DRe(0, 0) = DRe побитно — до счёта."""
    p = C.path(Ms, top)
    return ["%s(0, 0) ≠ %s побитно" % (nm, src) for nm, src, pk, rk in (("F", "RG-e", "F", "RG"), ("W", "W9-U1n", "W", "W9"), ("DRe", "W15-DRe", "DRe", "DRe")) if not _beq(p[pk], ref[rk])]


def build(d, tp, rv, Ms: list, top=None, kinds=IDS, x_of=None, pool=None, ref: dict | None = None) -> dict:
    c = Ms[0]["ctx"]
    d, tp, rv = _ns(d), _ns(tp), np.asarray(rv, np.float64)
    if not (_beq(d, _ns(c["d"])) and _beq(tp, _ns(c["tp"])) and len(rv) == c["n"]):
        raise SystemExit("build: d, t⁺ или длина rv ≠ кадру ядра — отказ")
    top = GR.labels(d, tp, rv)["top"] if top is None else np.asarray(top, bool)
    bad = _ref_bad(Ms, top, ref) if ref is not None else []
    if bad:
        raise SystemExit("build: " + "; ".join(bad) + " — отказ до счёта")
    out = {}
    for i in kinds:
        fr = assemble(Ms, walk(Ms, rv, top, KIND[i], pool, x_of), top, KIND[i])
        fr["d"], fr["t_plus"], fr["rv"] = d, tp, rv
        out[i] = fr[list(COLS)]
    return out


def _roles_bad(i: str, f: pd.DataFrame) -> list:
    """Контрольные обнуления и постоянство оценок в месяце."""
    z = lambda col: bool((f[col] == 0).all())                                           # noqa: E731
    need = {"AB-j": ("c_hat",), "AB-a": ("b_hat", "c_hat"), "AB-b": ("a_hat", "c_hat"), "AB-c": ("a_hat", "b_hat")}[i]
    out = ["%s: %s ≠ 0" % (i, col) for col in need if not z(col)]
    out += ["%s: %s не постоянна в месяце" % (i, col) for col in ("a_hat", "b_hat", "c_hat", "omega_a", "omega_b", "omega_c", "start", "f_opt")
            if f.groupby("refit")[col].nunique(dropna=False).max() > 1]
    return out


def _one_bad(i: str, f: pd.DataFrame, ref: dict, RG, W9, DRe) -> list:
    out = []
    for col, v in (("d", _ns(ref["d"])), ("t_plus", _ns(ref["tp"])), ("rv", ref["rv"]), ("RG", RG), ("W9", W9), ("DRe", DRe)):
        if not _feq(f[col].to_numpy(), v):
            out.append("%s: %s ≠ входу побитно" % (i, col))
    s, F = f["src"].to_numpy(object), f["F"].to_numpy(np.float64)
    if not set(s) <= {"RG", "AB"} or not (np.isfinite(F).all() and (F > 0).all()):
        return out + ["%s: src вне {RG, AB} или F не конечен / ≤ 0" % i]
    if not _beq(F[s == "RG"], RG[s == "RG"]):
        out.append("%s: F ≠ RG копии на строках src = RG" % i)
    ab = s == "AB"
    if i == "AB-c" and not _beq(F[ab], (RG * np.exp(f["c_hat"].to_numpy(np.float64)))[ab]):
        out.append("AB-c: F ≠ RG·exp(ĉ) на строках src = AB")
    nz = (f["a_hat"].to_numpy() != 0) | (f["b_hat"].to_numpy() != 0) | (f["c_hat"].to_numpy() != 0)
    if not (f["active"].to_numpy(bool)[ab].all() and nz[ab].all()):
        out.append("%s: строка src = AB без активного месяца или без ненулевой оценки" % i)
    return out + _roles_bad(i, f)


def series_bad(fr: dict, ref: dict) -> list:
    """Побитная сверка рядов с источником (ref: d, tp, rv, W9, DRe, RG), между собой (пул, n_inf, метка, refit общие) и с пересчётом метки."""
    n, out = len(ref["d"]), []
    for i in IDS:
        f = fr.get(i)
        if f is None or len(f) != n or list(f.columns) != list(COLS):
            out.append("%s: нет ряда, длина ≠ %d или колонки ≠ CARD разд. 5" % (i, n))
    if out:
        return out
    RG, W9, DRe = (np.asarray(ref[k], np.float64) for k in ("RG", "W9", "DRe"))
    for i in IDS:
        out += _one_bad(i, fr[i], ref, RG, W9, DRe)
    top = GR.labels(ref["d"], ref["tp"], ref["rv"])["top"]
    for i in IDS:
        out += ["%s: %s ≠ AB-j (общий пул, строки, метка)" % (i, c) for c in ("n_pool", "n_inf", "active", "refit", "top", "F_A", "RG") if not _feq(fr[i][c].to_numpy(), fr["AB-j"][c].to_numpy())]
        out += [] if _beq(fr[i]["top"].to_numpy(bool), top) else ["%s: метка ≠ drg_rule.labels" % i]
    return out


def real_bad(fr: dict, Ms: list) -> list:
    """Факты реальной рамки (CARD разд. 3): 44 активных месяца с 2023-04-03, S = 918 строк, из них «верх» 143; строка маски 2022-04-29 — RG."""
    f, c, out = fr["AB-j"], Ms[0]["ctx"], []
    S = f["active"].to_numpy(bool) & c["inf"]
    a = f[f["active"]]
    if a["refit"].nunique() != 44 or str(pd.Timestamp(a["refit"].min()).date()) != "2023-04-03":
        out.append("активные месяцы AB: число ≠ 44 или первый ≠ 2023-04-03")
    if int(S.sum()) != 918 or int((S & f["top"].to_numpy(bool)).sum()) != 143:
        out.append("строк S %d ≠ 918 или из них «верх» %d ≠ 143" % (S.sum(), (S & f["top"].to_numpy(bool)).sum()))
    m = f["d"] == pd.Timestamp("2022-04-29")
    if m.sum() != 1 or (f.loc[m, "src"] != "RG").any():
        out.append("строка маски 2022-04-29: нет или src ≠ RG")
    return out


def load(ps: Paths | None = None) -> dict:
    """sha входов (CARD разд. 5), d, t⁺ рядов = rck, rv всех = rck побитно, RG-e = switch(метка, DRe, W9) побитно. Единственное место чтения rv (после `require`)."""
    ps = ps or Paths()
    for k, p in ps.inp.items():
        if sha(p) != INPUTS[k][1]:
            raise SystemExit("%s: sha256 ≠ CARD разд. 5 — отказ" % INPUTS[k][0])
    if sha(ps.rgdoc) != RG_DOC[1] or json.loads(ps.rgdoc.read_text(encoding="utf-8")).get("sha256", {}).get("series", {}).get("RG-e") != INPUTS["RGe"][1]:
        raise SystemExit("%s: sha256 или sha RG-e ≠ CARD разд. 5 — отказ" % RG_DOC[0])
    rk = pd.read_parquet(ps.inp["rck"], columns=["d", "t_plus", "rv"])
    d, tp, rv = _ns(rk["d"]), _ns(rk["t_plus"]), rk["rv"].to_numpy(np.float64)
    if len(d) != N_D:
        raise SystemExit("rck: %d строк ≠ %d — отказ" % (len(d), N_D))
    out = dict(d=d, tp=tp, rv=rv, shas={**{INPUTS[k][0]: sha(p) for k, p in ps.inp.items()}, RG_DOC[0]: sha(ps.rgdoc)})
    for k, name in (("W9", "W9"), ("DRe", "DRe"), ("RGe", "RG")):
        a = pd.read_parquet(ps.inp[k], columns=["d", "t_plus", "F"] + ([] if k == "W9" else ["rv"]))
        if not (_beq(_ns(a["d"]), d) and _beq(_ns(a["t_plus"]), tp) and (k == "W9" or _beq(a["rv"].to_numpy(np.float64), rv))):
            raise SystemExit("%s: d, t_plus (и rv) ≠ rck побитно — отказ" % INPUTS[k][0])
        out[name] = a["F"].to_numpy(np.float64)
    if not _beq(GR.switch(GR.labels(d, tp, rv)["top"], out["DRe"], out["W9"])[0], out["RG"]):
        raise SystemExit("RG-e ≠ drg_rule.switch(метка, DRe, W9) побитно — отказ")
    return out


def require(ps: Paths | None = None) -> dict:
    """Сторож регистрации: id в ALL_TRIALS, ключ S.AB.registered (ids, n = 1105, reg_sha256 = sha REG.json), ADMIT.json admitted = true — до чтения rv."""
    ps = ps or Paths()
    ids = set(pd.read_csv(ps.trials, comment="#", dtype=str, keep_default_na=False)["id"]) if ps.trials.exists() else set()
    miss = [i for i in IDS if i not in ids]
    k = json.loads(ps.ckpt.read_text(encoding="utf-8")).get(KEY) if ps.ckpt.exists() else None
    bad = ["нет в ALL_TRIALS.csv: %s" % miss] if miss else []
    if not (isinstance(k, dict) and sorted(k.get("ids", [])) == sorted(IDS) and ps.reg.exists() and k.get("reg_sha256") == sha(ps.reg) and k.get("n") == N_REG):
        bad.append("нет ключа %s с ids AB, n = %d и reg_sha256 = sha REG.json" % (KEY, N_REG))
    try:
        ad = json.loads(ps.admit.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        ad = {}
    if ad.get("admitted") is not True:
        bad.append("нет ADMIT.json с admitted = true")
    elif isinstance(k, dict) and k.get("admit_sha256") != sha(ps.admit):
        bad.append("admit_sha256 ключа ≠ sha ADMIT.json")
    if bad:
        raise SystemExit("AB: " + "; ".join(bad) + " — счёт отказан (регистрация до прогона)")
    return k


def _same(df: pd.DataFrame, p: Path) -> bool:
    return p.exists() and df.equals(pd.read_parquet(p))


def _write(ps: Paths, fr: dict, D: dict) -> list:
    ps.out.mkdir(parents=True, exist_ok=True)
    new = [i for i in IDS if not ps.series[i].exists()]
    for i in new:
        fr[i].to_parquet(ps.series[i].with_name(ps.series[i].name + ".tmp"), index=False)
    for i in new:
        ps.series[i].with_name(ps.series[i].name + ".tmp").replace(ps.series[i])
    if new or not ps.passport.exists():
        code = {f: sha(Path(__file__).with_name(f)) for f in ("dab_core.py", "dab_rule.py")}
        pas = dict(v=V, time_local=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), sha256=dict(series={i: sha(ps.series[i]) for i in IDS}, code=code, inputs=D.get("shas", {})))
        tmp = ps.passport.with_name(ps.passport.name + ".tmp")
        tmp.write_text(json.dumps(pas, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
        tmp.replace(ps.passport)
    return new


def run(root=None, data: dict | None = None, store: dict | None = None, Ms: list | None = None) -> dict:
    """require → load → build (F(0, 0) = RG-e до счёта) → сверки → все проверки до первой записи → tmp + replace. `data`, `store`, `Ms` — подмена загрузчиков (проверки)."""
    ps = Paths(root)
    require(ps)
    D = data if data is not None else load(ps)
    Ms = Ms if Ms is not None else setup()
    fr = build(D["d"], D["tp"], D["rv"], Ms, ref=D)
    bad = series_bad(fr, D) + (real_bad(fr, Ms) if data is None else [])
    if data is None or store is not None:
        if store is None:
            from models_v2.s18 import wdr_data as WDD
            store = WDD.get()
        bad += GR.store_bad(D["d"], D["tp"], GR.labels(D["d"], D["tp"], D["rv"])["rv_d"], store)
    bad += [i + ": есть файл с иным содержимым — повторная запись отказана" for i in IDS if ps.series[i].exists() and not _same(fr[i], ps.series[i])]
    if bad:
        raise SystemExit("AB: " + "; ".join(bad) + " — запись отказана до первой записи")
    new = _write(ps, fr, D)
    f = fr["AB-j"]
    return dict(written=new, n_ab={i: int((fr[i]["src"] == "AB").sum()) for i in IDS}, n_months=int(f.loc[f["active"], "refit"].nunique()))


def _synthetic(Ms: list, seed: int = 49807) -> dict:
    """Мир W0 (нуль над RG): Y_i = μ_i·exp(−σ²/2 + σ ξ_i), σ = 0,5, μ_i = RG^syn_i = F(0, 0) при метке ℓ_i из Y_{<i} (треугольно, своя реализация метки); реальная RV не читается."""
    c = Ms[0]["ctx"]
    n, d, tp = c["n"], _ns(c["d"]), _ns(c["tp"])
    p0 = C.path(Ms, np.zeros(n, bool))
    xi, kk = np.random.default_rng(seed).standard_normal(n), np.searchsorted(tp, d, side="left")
    Y, ell = np.empty(n), np.zeros(n, bool)
    for i in range(n):
        k = int(kk[i])
        if k < i and tp[k] == d[i] and k >= GR.MINH:
            ell[i] = Y[k] > np.quantile(Y[:k], GR.QP)
        Y[i] = (p0["DRe"][i] if ell[i] else p0["W"][i]) * np.exp(-SIG0 ** 2 / 2 + SIG0 * xi[i])
    return dict(d=d, tp=tp, rv=Y, W9=p0["W"], DRe=p0["DRe"], RG=np.where(ell, p0["DRe"], p0["W"]), ell=ell)


def _nest_bad(Ms: list, D: dict) -> list:
    """Вложения: оценка ≡ 0 (x_of) и пустой пул → все четыре ряда = RG побитно на всех строках."""
    args, out = (D["d"], D["tp"], D["rv"], Ms), []
    zero = lambda kind, pr: np.zeros(2 if kind == "j" else 1)                            # noqa: E731
    for nm, kw in (("оценка ≡ 0", dict(x_of=zero)), ("пустой пул", dict(pool=lambda k: np.array([], int)))):
        fr = build(*args, **kw)
        out += ["вложение %s: %s ≠ RG побитно" % (nm, i) for i in IDS if not _beq(fr[i]["F"].to_numpy(np.float64), D["RG"])]
    return out


def _snap(ps: Paths) -> dict:
    return {str(p): sha(p) for p in [ps.ckpt, ps.trials, ps.reg, ps.admit, ps.passport, ps.rgdoc, *ps.inp.values(), *ps.series.values()]}


def check(root=None, data: dict | None = None, Ms: list | None = None) -> list:
    """Только читает: ряды есть — пересчёт и равенство файлам; нет — синтетика W0 seed 49807 (метки по Y = ℓ генератора, RG^syn = μ), два вызова build побитно равны, вложения. Снимок до и после."""
    ps = Paths(root)
    before, bad = _snap(ps), []
    have = [i for i in IDS if ps.series[i].exists()]
    if have and len(have) < len(IDS):
        bad.append("есть только ряды %s из %s" % (have, list(IDS)))
    else:
        Ms = Ms if Ms is not None else setup()
        D = data if data is not None else (load(ps) if have else _synthetic(Ms))
        if "ell" in D and not _beq(GR.labels(D["d"], D["tp"], D["rv"])["top"], D["ell"]):
            bad.append("метка drg_rule.labels(Y) ≠ метке генератора")
        a, b = build(D["d"], D["tp"], D["rv"], Ms, ref=D), build(D["d"], D["tp"], D["rv"], Ms, ref=D)
        bad += series_bad(a, D) + ["два вызова build: %s.%s различны" % (i, c) for i in IDS for c in COLS if not _feq(a[i][c].to_numpy(), b[i][c].to_numpy())]
        bad += ["%s: файл ≠ пересчёту" % i for i in IDS if have and not _same(a[i], ps.series[i])] + _nest_bad(Ms, D)
    return bad + (["проверка не только читает: %s изменён" % k for k, v in _snap(ps).items() if before[k] != v])


def main(a: list) -> int:
    if a == ["--run"]:
        r = run()
        print("записано: %s; строк src = AB %s; активных месяцев %d" % (", ".join(r["written"]) or "ничего (уже совпадает)", r["n_ab"], r["n_months"]))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: ряды AB-j/AB-a/AB-b/AB-c, вложения, повторяемость; файлы не тронуты")
        return 1 if bad else 0
    print("использование: --run | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
