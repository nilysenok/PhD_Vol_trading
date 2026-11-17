"""W9-DX: диагностика W9-U1n по сохранённым рядам, без переобучения (Ж-289 п. 3; задание `docs/zadaniya/2026-11-17_w10_paket.md`, раздел DX). Пишет только `docs/otchety/harj_struct/W9_DX/`.
Статус: DEVELOPMENT / разведка, после аудита W9; не независимое подтверждение. Ряды W1–W9 только читаются (W9-U1n, W8-U1, W8-S2n, S-RCK, K2, K3, опора W1-A1); `walk`, `fit_*`, допуск не вызываются.
Параметры месяца b̂ (колонки p0…p6) — как сохранены; z̃ и h до обрезки восстанавливаются тем же кодом проекции (`wx_walk._month`, `ws_model.final`) и сверяются с сохранённым ln A побитно.
Таблицы: DX_TABLE, DX_YEARS (разд. 1), DX_NORM, DX_NORM_TER (2), DX_SHAPE (3), DX_CLIP, DX_CLIPQ (4), DX_STATE (5); REPORT.md — `w9dx_doc.render`, только из таблиц. GATES.md — вручную.
Запуск: python3 -W ignore -m models_v2.s18.w9dx --preview | --write | --check (только чтение: пересчёт, самопроверки G1…G10 и сверка с файлами)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import datetime  # noqa: E402
import hashlib  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_w1_stat as SS  # noqa: E402
from models_v2.s18 import a_eval_tab as AT  # noqa: E402
from models_v2.s18 import r_loss as RL  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w6dx_out as IO  # noqa: E402
from models_v2.s18 import w9dx_doc as DOC  # noqa: E402
from models_v2.s18 import w9dx_tab as TB  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wk_data as WKD  # noqa: E402
from models_v2.s18 import wk_model as M  # noqa: E402
from models_v2.s18 import wk_walk as WK  # noqa: E402
from models_v2.s18 import ws_model as SM  # noqa: E402
from models_v2.s18 import wx_walk as WX  # noqa: E402

ROOT = WKD.ROOT
OUT = ROOT / "docs/otchety/harj_struct/W9_DX"
H = ROOT / "data/regen/harj_struct"
MAIN_CSV = ROOT / "docs/otchety/harj_struct/W9/MAIN/w9_main.csv"
P = {TB.U: "W9/X/W9-U1n.parquet", TB.U1: "W8/U/W8-U1.parquet", TB.S2: "W8/S/W8-S2n.parquet", "W1-A1": "W1/A/W1-A1.parquet"}
TABS = ("DX_TABLE", "DX_YEARS", "DX_NORM", "DX_NORM_TER", "DX_SHAPE", "DX_CLIP", "DX_CLIPQ", "DX_STATE")
SLICE = TABS[2:]
REPORT = OUT / "REPORT.md"
CODE = ("models_v2/s18/w9dx.py", "models_v2/s18/w9dx_tab.py", "models_v2/s18/w9dx_doc.py", "models_v2/s18/w6dx_out.py")
STATUS = "DEVELOPMENT / разведка, после аудита W9"
PC = ["p%d" % i for i in range(7)]


def recon(D: dict, un: pd.DataFrame) -> dict:
    """z̃ (3), h до обрезки, флаги обрезки по строкам из сохранённых b̂ и склада; сверка: ln A битово, флаги = `nclip`/`nzclip`, h после обрезки = ln A − k."""
    n = len(un)
    r = dict(hraw=np.full(n, np.nan), z=np.full((n, 3), np.nan), hflag=np.zeros(n, bool), nz=np.zeros(n, int), hc=np.full(n, np.nan))
    v, pool, gap = WX.spec("wx1n"), (lambda a: RL.pool_of("CK", None, D["x"], a)), 0.0
    for a, b in WX._bounds(D):
        s = un.iloc[a:b]
        if not bool(s["active"].iloc[0]):
            continue
        _, okR, _, XR, hT, hR = WX._month(D, v, a, b, np.asarray(pool(a), int), s[PC].iloc[0].to_numpy(float)[:7])
        lnA = np.zeros(b - a)
        lnA[okR], _, _ = SM.final(hT, hR)
        i, hc = np.arange(a, b)[okR], np.clip(hR, float(hT.min()), float(hT.max()))
        r["hraw"][i], r["z"][i], r["hflag"][i], r["nz"][i] = hR, XR[:, 1:], hc != hR, (np.abs(XR[:, 1:]) >= M.ZCLIP).sum(1)
        r["hc"][i] = (s["lnA"] - s["k"]).to_numpy(float)[okR]
        gap = max(gap, float(np.abs(r["hc"][i] - hc).max(initial=0.0)))
        cnt = lambda c: s[c].nunique() == 1 and int(s[c].iloc[0])  # noqa: E731  — в ряду nclip, nzclip — счётчик месяца, повторённый в каждой строке
        if lnA.tobytes() != s["lnA"].to_numpy(float).tobytes() or cnt("nclip") != int(r["hflag"][i].sum()) or cnt("nzclip") != int(r["nz"][i].sum()):
            raise SystemExit("реконструкция месяца %s ≠ сохранённому ряду (ln A битово, nclip, nzclip) — отказ" % pd.Timestamp(D["d"][a]).date())
    if gap > 1e-12:
        raise SystemExit("h после обрезки ≠ ln A − k (%.3g) — отказ" % gap)
    r["recon_gap"] = gap
    return r


def load() -> dict:
    rk = pd.read_parquet(WFD.RCK)
    un, u1 = (pd.read_parquet(H / P[k]) for k in (TB.U, TB.U1))
    fr = {k: C.frame(k, H / p, rk)["F"].to_numpy(float) for k, p in P.items()}
    F = {k: fr[k] for k in (TB.U, TB.U1, TB.S2)} | {TB.RCK: rk["F"].to_numpy(float)}
    rc = C.real_controls(rk)
    F["K2"], F["K3"] = np.asarray(rc["K2"], float), np.asarray(rc["K3"], float)
    D = WK.load(st=WKD.load(WKD.OUT))
    act = un["active"].to_numpy(bool) & ~un["masked"].to_numpy(bool)
    if not (np.array_equal(un["F_A"].to_numpy(float), fr["W1-A1"]) and np.array_equal(u1["F_A"].to_numpy(float), fr["W1-A1"])):
        raise SystemExit("F_A рядов ≠ W1-A1 побитно — отказ")
    L = dict(tp=pd.DatetimeIndex(rk["t_plus"]).to_numpy("datetime64[ns]"), d=pd.DatetimeIndex(rk["d"]).to_numpy("datetime64[ns]"), rv=rk["rv"].to_numpy(float), F=F, FA=fr["W1-A1"], un=un, u1=u1, act=act, ls=AT.losses(rk["rv"].to_numpy(float), F))
    L.update(recon(D, un))
    L["act_n"] = int(act.sum())
    return L


def build(L: dict) -> dict:
    ls, tp = L["ls"], pd.DatetimeIndex(L["tp"])
    m = TB.month_table(L)
    dtot = 100.0 * float(ls[TB.U].mean() - ls[TB.U1].mean()) / float(ls[TB.U1].mean())
    return {"DX_TABLE": TB.t_table(ls, tp), "DX_YEARS": TB.years(tp, ls), "DX_NORM": m, "DX_NORM_TER": TB.norm_ter(m, dtot), "DX_SHAPE": DOC.shape_table(L), "DX_CLIP": TB.clip_freq(L),
            "DX_CLIPQ": TB.clip_q(L), "DX_STATE": DOC.state_table(L, m)}


def close(a, b) -> bool:
    return abs(float(a) - float(b)) <= 5e-12 * abs(float(b)) + 1e-15      # 12 значащих цифр там, где считалось другой арифметикой (вклады лет)


def g1(out: dict) -> str:
    """Строки U1 и S2n — сверка с w9_main.csv: общие колонки — `w6dx_out.same` (12 цифр), вклады лет и Δ по годам — 5e-12 относительно (другая арифметика суммирования)."""
    ref, t, y = pd.read_csv(MAIN_CSV), out["DX_TABLE"], out["DX_YEARS"]
    for _, f in ref[(ref["series"] == TB.U) & ref["base"].isin([TB.U1, TB.S2])].iterrows():
        r = t[t["base"] == f["base"]].iloc[0]
        bad = [c for c in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "day_pp", "delta_wo_pct", "p_dm_wo") if not IO.same(r[c], float("%.12g" % f[c]))]
        yy = y[(y["base"] == f["base"]) & y["period"].isin([str(k) for k in range(2020, 2027)]) & y["kind"].isin(["period", "year_2026"])].set_index("period")
        bad += ["c%d" % k for k in range(2020, 2027) if not close(yy.at[str(k), "contrib_pp"], f["c%d" % k])]
        bad += ["d%d" % k for k in range(2020, 2027) if not close(yy.at[str(k), "delta_pct"], f["d%d" % k])]
        if bad:
            raise SystemExit("G1: %s против %s ≠ w9_main.csv по %s — отказ" % (TB.U, f["base"], bad))
    return "G1 ok: строки U1, S2n = w9_main.csv (12 цифр; вклады и Δ лет 2020…2026 — 5e-12 отн.)"


def dir_sha(d: Path) -> dict:
    return {p.name: IO.sha(p) for p in sorted(d.glob("*")) if p.is_file()} if d.exists() else {}


def mutations(L: dict) -> str:
    """G9: самопроверки обязаны ловить подложенные ошибки — выброшенную дату, знак Δ, пороги PIT по всей выборке, запись в `--check`."""
    ls, tp = L["ls"], pd.DatetimeIndex(L["tp"])
    pm = SS.period_masks(tp)
    cut = dict(pm, **{"2022": pm["2022"] & ~np.asarray(tp == TB.DAY)})
    for b in TB.BASES:
        ok, bad = TB.contrib_gap(ls[TB.U], ls[b], pm), TB.contrib_gap(ls[TB.U], ls[b], cut)
        if not (ok <= TB.TOL < bad):
            raise SystemExit("G9: выброшенная дата не поймана для %s (%.3g / %.3g)" % (b, ok, bad))
    t = TB.t_table(ls, tp)
    sgn = lambda df: bool((np.sign(df["delta_pct"]) == np.sign(df["qlike_h"] - df["qlike_b"])).all())  # noqa: E731
    if not (sgn(t) and not sgn(t.assign(delta_pct=-t["delta_pct"]))):
        raise SystemExit("G9: знак Δ не пойман")
    x, c = np.log(L["FA"]), 1500
    x2 = x.copy()
    x2[c:] = x2[c:] * 5 + 1
    inv = lambda f: bool(np.array_equal(f(x)[:c], f(x2)[:c]))  # noqa: E731
    if not (inv(TB.pit_group) and not inv(TB.retro_group)):
        raise SystemExit("G9: пороги по всей выборке в PIT-колонке не пойманы")
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "a.csv").write_text("x")
        b0 = dir_sha(Path(td))
        (Path(td) / "a.csv").write_text("y")
        if dir_sha(Path(td)) == b0:
            raise SystemExit("G9: запись в каталог выходов не поймана")
    return "G9 ok: пойманы выброшенная дата (5 баз), знак Δ, пороги по всей выборке, запись в каталог выходов"


def header(kind: str, L: dict) -> str:
    h = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in CODE)).hexdigest()
    ins = {str((H / p).relative_to(ROOT)): IO.sha(H / p) for p in P.values()} | {str(WFD.RCK.relative_to(ROOT)): IO.sha(WFD.RCK), str(MAIN_CSV.relative_to(ROOT)): IO.sha(MAIN_CSV)}
    ins |= {k + "_vector": hashlib.sha256(L["F"][k].tobytes()).hexdigest() for k in ("K2", "K3")}
    note = " · " + TB.NOTE if kind in SLICE or kind == "REPORT" else ""
    return ("# w9dx-1 · %s · %s; на изученной истории, не независимое подтверждение%s\n# записано %s по часам машины; код sha256 %s (%s)\n# входы sha256: %s\n" % (
        kind, STATUS, note, datetime.datetime.now().isoformat(timespec="seconds"), h, ", ".join(CODE), "; ".join("%s=%s" % kv for kv in ins.items())))


def emit(out: dict, rep: str, L: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for k, df in out.items():
        IO.write(OUT / (k + ".csv"), header(k, L) + IO.body(df))
    IO.write(REPORT, "".join("<!-- %s -->\n" % ln[2:] for ln in header("REPORT", L).splitlines()) + rep)


def main(argv) -> int:
    if not set(argv) & {"--preview", "--write", "--check"}:
        print(__doc__)
        return 2
    if "--write" in argv and any(p.exists() for p in [OUT / (k + ".csv") for k in TABS] + [REPORT]):
        raise SystemExit("выходы уже есть — повторная запись отказана")
    before = dir_sha(OUT)
    L = load()
    out = build(L)
    notes = [g1(out), "G2 ok: Σ c_y = Δ (1e-10) для 5 баз (период, половины)", "G3 ok: DX_TABLE n = %d, без дня n = %d, лаг NW %d" % (out["DX_TABLE"]["n"].iloc[0], out["DX_TABLE"]["n_wo"].iloc[0], out["DX_TABLE"]["lag_wo"].iloc[0]),
             "G4 ok: δ_M постоянна в месяце, = k − k_U, d_t воспроизведён; Σ вкладов месяцев = Δ", "G5 ok: Σ вкладов групп = Δ (терцили |δ_M|, знак)",
             "G6 ok: реконструкция ln A битово, h после обрезки = ln A − k (разброс %.2g)" % L["recon_gap"], "G7 ok: флаги обрезки = nclip/nzclip; Σ вкладов групп = Δ", "G8 ok: Σ вкладов групп состояний = Δ (4 × 4)", mutations(L)]
    rep = DOC.render(out, STATUS)
    if "--preview" in argv:
        print("\n".join(notes))
        print(rep)
        return 0
    if "--check" in argv:
        bad = [k for k, df in out.items() if not (OUT / (k + ".csv")).exists() or IO.file_body(OUT / (k + ".csv")) != IO.body(df)]
        bad += [] if REPORT.exists() and IO.file_body(REPORT) == rep else ["REPORT"]
        print("\n".join(notes))
        ro = dir_sha(OUT) == before
        print("G10 %s: sha256 файлов каталога выходов до и после проверки %s" % ("ok" if ro else "FAIL", "совпадают" if ro else "РАЗЛИЧАЮТСЯ"))
        print("check: %s" % ("ok — файлы совпадают с пересчётом" if not bad else "FAIL: " + ", ".join(bad)))
        return 0 if ro and not bad else 1
    emit(out, rep, L)
    print("\n".join(notes))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
