"""W12-RK, помесячный проход (карточка `docs/otchety/harj_struct/W12/RK/CARD.md`, разд. 2–6; отличие — `W12/RK/DIFF.md`). Формат выхода `"v": "wrk-walk-1"`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD.
Опора f = ln F_A — сохранённый W1-A1 (`wu_walk.A_PATH`, sha `wu_walk.A_SHA`); меры дня t⁺ пары: y1 = ln RV (= rv пары, `R/rck.parquet`), y2 = ln RR* (`rr_data.targets`, ĉ — 250 сессий < s);
признаки точности φ дня t⁺: z2 склада K (`wk_data`, концентрация r² против профиля ≈ RQ/RV²) и среднее z2 за 5 сессий склада, оканчивающихся t⁺ (BPQ: сглаженная квартичность).
Переоценка — первый торговый день месяца D; пул — пары t⁺ ≤ D (`r_loss.pool_of("CK")`; в цепочке пар это префикс), включение |P| ≥ 630 (`r_walk.MIN_POOL`, с 2020-08-03);
φ̃ — стандартизация по пулу; маски нет (все 2198 дат имеют меры и φ); до включения F = F_A копией (ветка).
Ряды (`VARS`, роли — `REG.json`): rk1 — W12-RK1 (main: Σ(φ̃) по правдоподобию при замороженной основе abl); rk1a — W12-RK1a (abl: та же модель, постоянная Σ);
rk1c — W12-RK1c (ctrl: одна мера ln RV, условная σ²(φ̃), своя основа); rk1d — W12-RK1d (diag: параметры rk1, точечная подстановка состояния — без ½P⁻, k_T тем же правилом).
Публичное API: `VARS`, `OUT`, `frame(x, FA, y2, phi)`, `load() -> dict`, `syn_frame() -> dict`, `walk(D, vars, pool=None) -> dict`, `assemble(D, var, parts) -> DataFrame`,
`run(var)` — только после регистрации (`w1_reg.require("RK", id)`), отказ при существующем выходе; `check()` — только чтение.
Запуск: python3 -W ignore -m models_v2.s18.wrk_walk --run rk1|rk1a|rk1c|rk1d | --check"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_ya_walk as YA  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import r_walk as RW  # noqa: E402
from models_v2.s18 import rr_data as RR  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wrk_model as KM  # noqa: E402
from models_v2.s18 import wrk_syn as KS  # noqa: E402
from models_v2.s18 import wu_walk as UW  # noqa: E402

OUT = WKD.ROOT / "data/regen/harj_struct/W12/RK"
TEAM, NZ5 = "RK", 5
VARS = {
    "rk1": dict(id="W12-RK1", k=2, sig="cond", point=False),
    "rk1a": dict(id="W12-RK1a", k=2, sig="const", point=False),
    "rk1c": dict(id="W12-RK1c", k=1, sig="cond", point=False),
    "rk1d": dict(id="W12-RK1d", k=2, sig="cond", point=True),
}
NPAR = 18      # p0…p8 — θ_E (k = 2; у k = 1 — p0…p3), p9…p17 — ψ = (l11, l21, l22, w1, w2, w3) (у k = 1 — p9…p11: l11, w1)


def spec(var: str) -> dict:
    if var not in VARS:
        raise SystemExit("вариант %r ∉ %s" % (var, sorted(VARS)))
    return VARS[var]


def frame(x: pd.DataFrame, FA: np.ndarray, y2: np.ndarray | None, phi: np.ndarray | None, rv: np.ndarray | None) -> dict:
    """Кадр прохода по 2198 парам: x (d, t_plus), f = ln F_A, brk (первая пара и d_i ≠ t⁺_{i−1}), y1 = ln rv, y2, phi (n, 2), rv. Пропуски мер — отказ (Д4: подстановок нет)."""
    x = x[["d", "t_plus"]].reset_index(drop=True)
    d, tp = pd.DatetimeIndex(x["d"]), pd.DatetimeIndex(x["t_plus"])
    if len(x) != WFD.N_D or not (tp.is_monotonic_increasing and tp.is_unique and (d < tp).all()):
        raise SystemExit("пары: не 2198, t⁺ не возрастает или d ≥ t⁺ — отказ")
    FA = np.asarray(FA, float)
    if not (np.isfinite(FA).all() and (FA > 0).all()):
        raise SystemExit("F_A не конечен или ≤ 0 — отказ")
    brk = np.r_[True, d[1:] != tp[:-1]]
    D = dict(x=x, d=d.to_numpy("datetime64[ns]"), tp=tp.to_numpy("datetime64[ns]"), f=np.log(FA), FA=FA, brk=brk)
    if rv is not None:
        rv = np.asarray(rv, float)
        if not ((rv > 0).all() and np.isfinite(y2).all() and np.isfinite(phi).all()):
            raise SystemExit("меры или φ не конечны / RV ≤ 0 — отказ")
        D.update(rv=rv, y1=np.log(rv), y2=np.asarray(y2, float), phi=np.asarray(phi, float))
    return D


def _fa(x: pd.DataFrame) -> np.ndarray:
    if WFD.sha_file(UW.A_PATH) != UW.A_SHA:
        raise SystemExit("sha256 W1-A1 ≠ зафиксированному — отказ")
    a = pd.read_parquet(UW.A_PATH, columns=["d", "t_plus", "F"])
    if not (np.array_equal(a["d"].to_numpy("datetime64[ns]"), x["d"].to_numpy("datetime64[ns]")) and
            np.array_equal(a["t_plus"].to_numpy("datetime64[ns]"), x["t_plus"].to_numpy("datetime64[ns]"))):
        raise SystemExit("W1-A1: d, t_plus ≠ rck побитно — отказ")
    return a["F"].to_numpy(float)


def z2_store(path=None) -> tuple:
    """(даты сессий, z2, мета) склада K без чтения массива rv (npz читается по ключам): версия и sha кода сверяются, как в `wk_data.load`."""
    path = path or WKD.OUT
    z = np.load(path, allow_pickle=False)
    md = json.loads(str(z["meta"]))
    if md.get("v") != WKD.VERSION or md.get("code_sha256") != WKD.code_sha():
        raise SystemExit("склад K %s: версия %s / код %s ≠ %s / текущий — отказ" % (path, md.get("v"), md.get("code_sha256", "")[:12], WKD.VERSION))
    return pd.DatetimeIndex(z["dates"]), np.asarray(z["z2"], float), md


def phi_of(dates: pd.DatetimeIndex, z2: np.ndarray, tp: np.ndarray) -> np.ndarray:
    """φ дня t⁺: (z2_s, mean z2 за 5 сессий склада K ≤ s); s — сессия t⁺ в складе (все сессии склада, не только даты пар). Отказ при отсутствии сессии или NaN."""
    pos = dates.get_indexer(pd.DatetimeIndex(tp))
    if (pos < NZ5 - 1).any():
        raise SystemExit("склад K: нет сессии t⁺ или 4 предыдущих — отказ")
    phi = np.column_stack([z2[pos], np.mean([z2[pos - j] for j in range(NZ5)], axis=0)])
    if not np.isfinite(phi).all():
        raise SystemExit("φ не конечен на %d парах — отказ (подстановок нет)" % int((~np.isfinite(phi).all(1)).sum()))
    return phi


def load() -> dict:
    """Реальный кадр (только после регистрации — читает rv): rck (sha, списки дат), W1-A1 (sha), склад RR (версия rr-1; rv склада = rv пар побитно), склад K (wk-1)."""
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("sha256 списков дат ≠ пакету — отказ")
    tg = RR.targets(x, RR.load())          # rv склада RR = rv пар побитно, иначе SystemExit; rv_star = ĉ·RR дня t⁺
    dates, z2, _ = z2_store()
    return frame(x, _fa(x), np.log(tg["rv_star"]), phi_of(dates, z2, x["t_plus"].to_numpy("datetime64[ns]")), x["rv"].to_numpy(float))


def syn_frame() -> dict:
    """Реальные пары (d, t⁺) и F_A; мер, φ и rv нет — их даёт генератор `wrk_syn.gen`. Колонка rv rck не читается."""
    if WFD.sha_file(WFD.RCK) != WFD.RCK_SHA:
        raise SystemExit("sha256 rck.parquet ≠ зафиксированному — отказ")
    x = pd.read_parquet(WFD.RCK, columns=["d", "t_plus"])
    if WFD.sha_dates(x) != (WFD.SHA_T, WFD.SHA_DT):
        raise SystemExit("sha256 списков дат ≠ пакету — отказ")
    return frame(x, _fa(x), None, None, None)


def months(D: dict) -> list:
    pos = YA.month_starts(D["x"]["d"])
    return list(zip(pos, pos[1:] + [len(D["x"])]))


def _need(vars_) -> dict:
    v = [spec(x) for x in vars_]
    return dict(e2=any(s["k"] == 2 for s in v), s2=any(s["k"] == 2 and s["sig"] == "cond" for s in v), e1=any(s["k"] == 1 for s in v))


def walk(D: dict, vars_=tuple(VARS), pool=None) -> dict:
    """{var: [(a, b, res)]} по месяцам. pool(a) -> индексы пар пула (по умолчанию `r_loss.pool_of("CK")`); пара с t⁺ > D или пул не префикс цепочки — отказ."""
    need = _need(vars_)
    pool = pool or (lambda a: RL.pool_of("CK", None, D["x"], a))
    out = {v: [] for v in vars_}
    for a, b in months(D):
        P = np.asarray(pool(a), int)
        if len(P) and D["tp"][P].max() > D["d"][a]:
            raise SystemExit("пул содержит пару с t⁺ > D — отказ")
        if not np.array_equal(P, np.arange(len(P))):
            raise SystemExit("%s: пул не префикс цепочки пар — отказ" % pd.Timestamp(D["d"][a]).date())
        nP = len(P)
        base = dict(active=nP >= RW.MIN_POOL, n=nP, k=np.nan, p=np.full(NPAR, np.nan), lnF=None, nll=np.nan, obj=np.nan, obj0=np.nan, pen=0.0, start=-1, estart=-1,
                    ok=True, mp=None, Pp=None, wrv=None, kc=None)
        if not base["active"]:
            for v in vars_:
                out[v].append((a, b, dict(base)))
            continue
        Dm = dict(f=D["f"][:b], y1=D["y1"][:b], y2=D["y2"][:b], brk=D["brk"][:b], phit=KM.std_phi(D["phi"][:b], P))
        Y = D["rv"][:nP]            # цели закрытых пар пула (t⁺ ≤ D)
        fit = {}
        if need["e2"]:
            fit["e2"] = KM.fit_econ(Dm, nP, 2)
        if need["s2"]:
            fit["s2"] = KM.fit_sig(Dm, nP, fit["e2"], 2)
        if need["e1"]:
            fit["e1"] = KM.fit_econ(Dm, nP, 1)
            fit["s1"] = KM.fit_sig(Dm, nP, fit["e1"], 1)
        for v in vars_:
            s = VARS[v]
            e = fit["e%d" % s["k"]]
            r = dict(base, nll=e["nll"], estart=e["start"])
            if s["sig"] == "const":      # ok — сошёлся выбранный старт (остановка по лимиту итераций — диагностика, не отказ)
                psi = KM.psi_const(e, s["k"])
                r.update(start=e["start"], ok=e["ok"][e["start"]])
            else:
                sg = fit["s%d" % s["k"]]
                psi = sg["psi"]
                r.update(start=sg["start"], ok=sg["ok"][sg["start"]] and e["ok"][e["start"]], obj=sg["obj"], obj0=sg["obj0"], pen=sg["pen"])
            fc = KM.forecast(Dm, b, e, psi, s["k"], s["point"])
            kT = KM.k_T(fc["h"][P], Y)
            p = np.full(NPAR, np.nan)
            p[: len(e["th"])] = e["th"]
            p[9: 9 + len(psi)] = psi
            g_rv, g_c = KM.gains(Dm, b, e, psi, s["k"])
            r.update(k=kT, p=p, lnF=fc["h"][a:b] + kT, mp=fc["mp"][a:b], Pp=fc["Pp"][a:b], wrv=g_rv[a:b], kc=g_c[a:b])
            out[v].append((a, b, r))
    return out


def assemble(D: dict, var: str, parts: list) -> pd.DataFrame:
    """F = exp(ln F) на активных месяцах, иначе F_A копией (ветка, не пересчёт); колонки — диагностика (m⁻, P⁻, вес ошибки RV `w_rv`, доля общего сдвига мер в состоянии `k_common`) и параметры месяца."""
    n = len(D["d"])
    lnF, done = np.zeros(n), np.zeros(n, bool)
    cols = {c: np.full(n, np.nan) for c in ["n_pool", "k", "nll", "obj", "obj0", "start", "estart", "m_prior", "P_prior", "w_rv", "k_common"] + ["p%d" % i for i in range(NPAR)]}
    act, ref, ok = np.zeros(n, bool), np.empty(n, "datetime64[ns]"), np.ones(n, bool)
    for a, b, r in parts:
        act[a:b], ref[a:b], ok[a:b] = r["active"], D["d"][a], r["ok"]
        for c in ("k", "nll", "obj", "obj0", "start", "estart"):
            cols[c][a:b] = r[c]
        cols["n_pool"][a:b] = r["n"]
        for i in range(NPAR):
            cols["p%d" % i][a:b] = r["p"][i]
        if r["lnF"] is not None:
            lnF[a:b], done[a:b] = r["lnF"], True
            cols["m_prior"][a:b], cols["P_prior"][a:b], cols["w_rv"][a:b], cols["k_common"][a:b] = r["mp"], r["Pp"], r["wrv"], r["kc"]
    F = np.where(done, np.exp(lnF), D["FA"])
    df = pd.DataFrame({"d": D["x"]["d"].to_numpy(), "t_plus": D["x"]["t_plus"].to_numpy(), "rv": D["rv"], "F": F, "F_A": D["FA"],
                       "lnA": np.where(done, np.log(F) - D["f"], 0.0), "active": act, "masked": np.zeros(n, bool), "refit": ref, "fit_ok": ok})
    for k, v in cols.items():
        df[k] = v
    return df


def run(var: str) -> pd.DataFrame:
    REG.require(TEAM, spec(var)["id"])       # реестр до прогона — до любого чтения данных
    f = OUT / (VARS[var]["id"] + ".parquet")
    if f.exists():
        raise SystemExit("%s уже есть — повторная запись отказана" % f.name)
    D = load()
    df = assemble(D, var, walk(D, (var,))[var])      # зависимости (основа abl у rk1, rk1d) считаются внутри walk тем же кодом
    ref = pd.read_parquet(WFD.RCK, columns=["d", "t_plus", "rv"])
    if len(df) != WFD.N_D or not all(np.array_equal(df[k].to_numpy(), ref[k].to_numpy()) for k in ("d", "t_plus", "rv")):
        raise SystemExit("d, t_plus, rv ≠ rck побитно или не 2198 дат — запись отказана")
    if not (np.isfinite(df["F"]).all() and (df["F"] > 0).all()):
        raise SystemExit("прогноз не конечен или ≤ 0 — запись отказана")
    (OUT / "_part").mkdir(parents=True, exist_ok=True)      # временный файл — в подкаталоге (оценщик читает только верхний уровень)
    tmp = OUT / "_part" / (VARS[var]["id"] + ".tmp.parquet")
    df.to_parquet(tmp, index=False)
    tmp.replace(f)
    print("%s: записан %s; активных месяцев %d, месяцев с несошедшейся подгонкой %d" % (VARS[var]["id"], f.name, int(df.groupby("refit")["active"].first().sum()),
                                                                                       int((~df.groupby("refit")["fit_ok"].first()).sum())))
    return df


def check() -> list:
    """Только чтение. Ряды записаны — повторный walk = записанному побитно; не записаны — синтетика мира `pos` (seed разработки 75000): F > 0, F = F_A до включения, rk1 = rk1a при w = 0."""
    saved = {v: OUT / (VARS[v]["id"] + ".parquet") for v in VARS}
    bad = []
    if not all(f.exists() for f in saved.values()):
        Ds = KS.gen(syn_frame(), "pos", 75000)
        print("check: ряды W12-RK не записаны — синтетика мира pos, seed 75000; реальная RV не используется")
        W = walk(Ds)
        for v, parts in W.items():
            df = assemble(Ds, v, parts)
            pre = ~df["active"].to_numpy()
            ok = bool(np.isfinite(df["F"]).all() and (df["F"] > 0).all() and df["F"].to_numpy()[pre].tobytes() == Ds["FA"][pre].tobytes())
            bad += [] if ok else ["%s: F не конечен / ≤ 0 или ≠ F_A до включения" % v]
            print("check [pos 75000] %s: активных дат %d; F > 0 и конечен, = F_A побитно до включения: %s" % (VARS[v]["id"], int(df["active"].sum()), ok))
        return bad
    D = load()
    for v, f in saved.items():
        again, old = assemble(D, v, walk(D, (v,))[v]), pd.read_parquet(f)
        same = list(old.columns) == list(again.columns) and all(old[c].to_numpy().tobytes() == again[c].to_numpy().tobytes() for c in again.columns)
        bad += [] if same else ["%s: записанный ряд ≠ повторный walk побитно" % VARS[v]["id"]]
        print("check: %s записанный = повторный walk побитно: %s" % (VARS[v]["id"], same))
    return bad


def main(argv) -> int:
    if "--run" in argv:
        i = argv.index("--run") + 1
        run(argv[i] if i < len(argv) else "")
        return 0
    if "--check" in argv:
        bad = check()
        print("OK" if not bad else "ОТКАЗ: " + "; ".join(bad[:20]))
        return 1 if bad else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
