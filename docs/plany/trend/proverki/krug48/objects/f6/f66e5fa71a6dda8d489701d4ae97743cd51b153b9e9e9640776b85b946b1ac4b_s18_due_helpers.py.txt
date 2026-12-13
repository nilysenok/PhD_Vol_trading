"""UE, тестировщик Т-А: общие помощники для `tests/test_s18_due_rule*.py`, `tests/test_s18_due_reg*.py` (тестов в этом файле нет).
- `mutant(mod, pairs, tag)` — копия `models_v2/s18/<mod>.py` в scratchpad `ut_a/` с заменами (нет якоря — RuntimeError: ошибка теста, не «поймано»).
- `world(seed, ...)` — синтетический мир: треугольная генерация RV, истина «недооценка продолжается» (β0 > 0) или «снижается» (β0 < 0).
- `ref_x`, `ref_zx`, `ref_beta`, `ref_build` — независимый путь выпуска UE на чистом python (пара по равенству t⁺ = d, бисекция для β̂, ĉ; `due_rule` не вызывается).
- `copy_reg_root(tmp)` — копия реестра и ключей во временном каталоге (REG.json и ADMIT.json собираются там); боевые файлы не пишутся.
Seeds тестов: 49400…49499 (SEEDS.md). Реальная RV не используется."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
UEDOC = ROOT / "docs/otchety/harj_struct/DRE/UE"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/ut_a")
CAUGHT = (AssertionError, SystemExit, RuntimeError, ValueError, KeyError, TypeError, AttributeError, IndexError, pytest.fail.Exception)   # Failed — «DID NOT RAISE» внутри сценария
IDS = ("UE-x", "UE-c", "UE-k")
_N = [0]


def mutant(mod: str, pairs=(), tag: str = "m"):
    SCR.mkdir(parents=True, exist_ok=True)
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    _N[0] += 1
    f = SCR / ("%s_%s_%d.py" % (mod, tag, _N[0]))
    f.write_text(src, encoding="utf-8")
    sp = importlib.util.spec_from_file_location("ut_a_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    m.ROOT = ROOT
    m.PATH = f
    return m


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ("каталог:%s" % sorted(x.name for x in p.rglob("*")) if p.exists() else "нет")


def guard_snapshot() -> dict:
    """Боевые артефакты (№ 204 г): реестр, ключи, rck, выходы UE, ADMIT / FREEZE / паспорт — до и после тестов. REG.json пишет другой кодер — не охраняется."""
    ps = [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "data/regen/harj_struct/R/rck.parquet",
          ROOT / "data/regen/harj_struct/DRE/UE", UEDOC / "ADMIT.json", UEDOC / "FREEZE.json", UEDOC / "UE_SERIES.json"]
    return {str(p): sha(p) for p in ps}


def must_refuse(fn, what: str = "") -> None:
    try:
        fn()
    except SystemExit:
        return
    raise AssertionError("не отказано: %s" % what)


def world(seed: int, n: int = 1250, beta0: float = 0.4, noise: float = 0.25, p_skip: float = 0.03, zero_x: bool = False, start: str = "2010-01-01") -> dict:
    """d_i = D[i], t⁺_i = D[i+1+s_i] (дыры календаря → строки без пары сессии); W9, DRe — прогнозы на t⁺_i; RG — побитная копия одного из двух;
    rv_j = RG_j·exp(β0·x_j + шум): x_j — независимо считанная недооценка сессии d_j обоими прогнозами (треугольно, rv_k, k < j). zero_x: rv ≪ прогнозов → x ≡ 0."""
    rng = np.random.default_rng(seed)
    s = np.cumsum(rng.random(n) < p_skip)
    D = pd.date_range(start, periods=n + 1 + int(s.max()), freq="D")
    d, tp = D[:n].to_numpy("datetime64[ns]"), D[np.arange(n) + 1 + s].to_numpy("datetime64[ns]")
    W9 = np.exp(0.3 * rng.standard_normal(n))
    DRe = W9 * np.exp(0.2 * rng.standard_normal(n))
    RG = np.where(rng.random(n) < 0.5, DRe, W9)
    xi, pos, rv = rng.standard_normal(n), {int(t): k for k, t in enumerate(tp.view(np.int64))}, np.zeros(n)
    for j in range(n):
        k = pos.get(int(d[j].view(np.int64)))
        x = 0.0 if k is None or k >= j else max(0.0, math.log(rv[k] / max(W9[k], DRe[k])))
        rv[j] = RG[j] * math.exp(beta0 * x + noise * xi[j] - noise * noise / 2) * (0.2 if zero_x else 1.0)
    return dict(d=d, tp=tp, rv=rv, W9=W9, DRe=DRe, RG=RG)


def args(D) -> tuple:
    return D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["RG"]


def ref_x(d, tp, rv, W9, DRe) -> dict:
    pos = {int(t): k for k, t in enumerate(np.asarray(tp, "datetime64[ns]").view(np.int64))}
    n, x, k_, den, rvd = len(d), np.full(len(d), np.nan), np.full(len(d), -1), np.full(len(d), np.nan), np.full(len(d), np.nan)
    for i in range(n):
        k = pos.get(int(np.asarray(d, "datetime64[ns]")[i].view(np.int64)))
        if k is None or k >= i:
            continue
        k_[i], den[i] = k, max(W9[k], DRe[k])
        if math.isfinite(rv[k]):
            rvd[i], x[i] = rv[k], max(0.0, math.log(rv[k] / den[i]))
    return dict(x=x, k=k_, den=den, rv_d=rvd)


def ref_zx(xT, xR) -> dict:
    n = len(xT)
    m = sum(xT) / n
    s = math.sqrt(sum((v - m) ** 2 for v in xT) / (n - 1))
    if s == 0:
        return dict(zT=[0.0] * n, zR=[0.0] * len(xR), m=m, s=0.0)
    cap = m + 4 * s
    zT = [min(v, cap) / s for v in xT]
    zm = max(zT)
    return dict(zT=zT, zR=[min(min(v, cap) / s, zm) for v in xR], m=m, s=s, cap=cap, zmax=zm, low=(m - 4 * s > 0) or min(zT) > 0)


def grad(b, z, U) -> float:
    """f′(b) для f = mean[U e^{−bz} + bz] + 0,25 b² — своя формула."""
    return sum(zi * (1 - ui * math.exp(-b * zi)) for zi, ui in zip(z, U)) / len(z) + 0.5 * b


def ref_beta(z, U) -> float:
    """max(0, argmin f): f строго выпукла → бисекция по f′; f′(0) ≥ 0 → 0."""
    if grad(0.0, z, U) >= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    while grad(hi, z, U) < 0:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if grad(mid, z, U) < 0 else (lo, mid)
    return (lo + hi) / 2


def ref_build(d, tp, rv, W9, DRe, RG, min_pool: int = 630) -> dict:
    """Независимый путь UE: месяцы по первому дню, пул t⁺ ≤ D, ≥ min_pool, z без центрирования, UE-k = min(UE-x, max(W9, DRe)). Возвращает массивы F, src и поля."""
    n, X = len(d), ref_x(d, tp, rv, W9, DRe)
    x, U = X["x"], rv / RG
    ts, dd = pd.DatetimeIndex(d), np.asarray(d, "datetime64[ns]")
    starts = [i for i in range(n) if i == 0 or (ts[i].year, ts[i].month) != (ts[i - 1].year, ts[i - 1].month)]
    o = {k: np.full(n, np.nan) for k in ("z", "beta", "c", "s_T", "cap_T", "z_max")}
    o.update(n_pool=np.zeros(n, int), n_train=np.zeros(n, int), active=np.zeros(n, bool), refit=np.empty(n, "datetime64[ns]"))
    for a, b in zip(starts, starts[1:] + [n]):
        P = [j for j in range(n) if tp[j] <= dd[a]]
        o["n_pool"][a:b], o["refit"][a:b] = len(P), dd[a]
        if len(P) < min_pool:
            continue
        T = [j for j in P if math.isfinite(x[j])]
        R = [i for i in range(a, b) if math.isfinite(x[i])]
        o["active"][a:b], o["n_train"][a:b] = True, len(T)
        o["c"][a:b] = ref_beta([1.0] * len(T), [U[j] for j in T]) if T else np.nan
        if len(T) < 2:
            continue
        Z = ref_zx([x[j] for j in T], [x[i] for i in R])
        o["s_T"][a:b] = Z["s"]
        if Z["s"] > 0:
            o["beta"][a:b], o["cap_T"][a:b], o["z_max"][a:b] = ref_beta(Z["zT"], [U[j] for j in T]), Z["cap"], Z["zmax"]
            o["z"][R] = Z["zR"]
    fin, cmax = np.isfinite(x), np.maximum(W9, DRe)
    with np.errstate(invalid="ignore"):
        h = o["beta"] * o["z"]
        upx = o["active"] & fin & (o["s_T"] > 0) & (h > 0)
        upc = o["active"] & fin & (o["c"] > 0)
    Fx = np.where(upx, RG * np.exp(np.where(upx, h, 0.0)), RG)
    Fc = np.where(upc, RG * np.exp(np.where(upc, o["c"], 0.0)), RG)
    Fk = np.where(upx, np.minimum(Fx, cmax), RG)
    return dict(x=X, o=o, F={"UE-x": Fx, "UE-c": Fc, "UE-k": Fk}, upx=upx, upc=upc, cap=upx & (Fx > cmax))


def copy_reg_root(tmp) -> Path:
    """Копия реестра и ключей; UE/: CARD.md, STAT_PLAN.md (копии), REG.json (due-reg-1, роли, card_sha256 копии), ADMIT.json (admitted = true). Хвостовая строка ZZ-extra: N ≠ числу строк."""
    r = Path(tmp)
    h, u = r / "docs/otchety/harj_x1", r / "docs/otchety/harj_struct/DRE/UE"
    h.mkdir(parents=True)
    u.mkdir(parents=True)
    tr = (ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv").read_text(encoding="utf-8")
    keep = [ln for ln in tr.splitlines(keepends=True) if not ln.startswith(("UE-x,", "UE-c,", "UE-k,"))]
    (h / "ALL_TRIALS.csv").write_text("".join(keep) + "ZZ-extra,n,f,p,зарегистрирована,01.01.2026 00:00:00\n", encoding="utf-8")
    cp = json.loads((ROOT / "docs/otchety/harj_x1/CHECKPOINT.json").read_text(encoding="utf-8"))
    cp.pop("S.UE.registered", None)
    (h / "CHECKPOINT.json").write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    for f in ("CARD.md", "STAT_PLAN.md"):
        (u / f).write_bytes((UEDOC / f).read_bytes())
    roles = {"UE-x": "main", "UE-c": "ctrl", "UE-k": "ctrl"}
    rows = [dict(id=i, name="имя " + i, formula="формула " + i, params="параметры " + i, status="статус " + i, role=roles[i]) for i in IDS]
    (u / "REG.json").write_text(json.dumps(dict(v="due-reg-1", team="UE", card_sha256=sha(u / "CARD.md"), rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
    (u / "ADMIT.json").write_text(json.dumps({"v": "due-admit-1", "admitted": True}), encoding="utf-8")
    return r


def reg_state(tmp) -> Path:
    """Корень в состоянии «зарегистрировано»: ALL_TRIALS (строки UE, затем хвост ZZ), CHECKPOINT с ключом S.UE.registered, UE/REG.json, UE/ADMIT.json (admitted = true)."""
    r = Path(tmp)
    u, h = r / "docs/otchety/harj_struct/DRE/UE", r / "docs/otchety/harj_x1"
    u.mkdir(parents=True)
    h.mkdir(parents=True)
    (u / "REG.json").write_text('{"v": "due-reg-1"}', encoding="utf-8")
    (u / "ADMIT.json").write_text(json.dumps({"v": "due-admit-1", "admitted": True}), encoding="utf-8")
    rows = ["id,name,formula,params,status,registered_at\n"] + ["%s,n,f,p,s,01.01.2026 00:00:00\n" % i for i in (*IDS, "ZZ")]
    (h / "ALL_TRIALS.csv").write_text("".join(rows), encoding="utf-8")
    key = dict(ids=list(IDS), reg_sha256=sha(u / "REG.json"), admit_sha256=sha(u / "ADMIT.json"))
    (h / "CHECKPOINT.json").write_text(json.dumps({"S.UE.registered": key}, indent=1, sort_keys=True), encoding="utf-8")
    return r


BREAKS = ("no_key", "ids_incomplete", "missing_id", "reg_sha", "no_admit", "admit_false", "admit_false_sha_ok", "admit_sha", "no_trials")


def break_state(r: Path, how: str) -> None:
    ck, tr, u = r / "docs/otchety/harj_x1/CHECKPOINT.json", r / "docs/otchety/harj_x1/ALL_TRIALS.csv", r / "docs/otchety/harj_struct/DRE/UE"
    cp = json.loads(ck.read_text(encoding="utf-8"))
    if how == "no_key":
        ck.write_text("{}", encoding="utf-8")
    elif how == "ids_incomplete":
        cp["S.UE.registered"]["ids"] = ["UE-x", "UE-c"]
        ck.write_text(json.dumps(cp), encoding="utf-8")
    elif how == "missing_id":
        tr.write_text("".join(x for x in tr.read_text(encoding="utf-8").splitlines(True) if not x.startswith("UE-k,")), encoding="utf-8")
    elif how == "reg_sha":
        (u / "REG.json").write_text('{"v": "due-reg-1", "x": 1}', encoding="utf-8")
    elif how == "no_admit":
        (u / "ADMIT.json").unlink()
    elif how == "admit_false":
        (u / "ADMIT.json").write_text(json.dumps({"v": "due-admit-1", "admitted": False}), encoding="utf-8")
    elif how == "admit_false_sha_ok":      # ключ хранит sha ADMIT с admitted = false: отказ обязан сработать именно по admitted
        (u / "ADMIT.json").write_text(json.dumps({"v": "due-admit-1", "admitted": False, "x": 2}), encoding="utf-8")
        cp["S.UE.registered"]["admit_sha256"] = sha(u / "ADMIT.json")
        ck.write_text(json.dumps(cp), encoding="utf-8")
    elif how == "admit_sha":
        (u / "ADMIT.json").write_text(json.dumps({"v": "due-admit-1", "admitted": True, "x": 1}), encoding="utf-8")
    elif how == "no_trials":
        tr.unlink()
    else:
        raise ValueError(how)
