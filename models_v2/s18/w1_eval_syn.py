"""W1-EVAL `--self-test` (`W1_STAT_PLAN.md`): известные ответы на синтетике во временном дереве (env `W1_TMP` — каталог для него) и сверка реальных контролей пакета; боевые файлы не пишет.
Проверяется: QLIKE (формула и через путь оценщика), Δ — независимым счётом, Σ вкладов периодов = Δ, Холм с N из СВОЕГО ключа (не максимум по ключам — приманка `S.ZZ.registered` n = 5000; не число строк; последовательный N регистратора отказан),
Холм волны m = 12, «подтверждено» на явном выигрыше, правило изменения прогноза («почти не меняют» при x = 10⁻⁴), отказы входов (parquet без регистрации, id без parquet, rv на 1 ulp, F ≤ 0, NaN, sha дат, REG.json после регистрации, два abl),
цикл `--team` → `--check` (только читает) → `--commit` (ключ до строки, повтор отказан, «проверено» только с VERIFY.md, порча таблицы ловится), реальные контроли: sha дат D_M и QLIKE S-RCK … K3 = пакету (6 знаков).
API: `self_test() -> list` замечаний (пусто — ok)."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import w1_eval as E
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T

PACKAGE_Q = {"S-RCK": 0.215027, "S-RCD": 0.214841, "X1": 0.216427, "W5-G": 0.215477, "K1": 0.243685, "K2": 0.218812, "K3": 0.219520}


def _ql(rv, f) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0


def _holm(p, N) -> list:
    """Независимая запись Холма: p_(r) отсортированы по возрастанию, adj_(r) = max_{j ≤ r} min(1, (N − j)·p_(j)), r с нуля."""
    order, out, run = sorted(range(len(p)), key=lambda i: p[i]), [0.0] * len(p), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (N - r) * p[i]))
        out[i] = run
    return out


def _world(root: Path) -> dict:
    rng = np.random.default_rng(7)
    tp = pd.bdate_range("2018-01-04", periods=C.N_D)
    d = pd.DatetimeIndex([tp[0] - pd.offsets.BDay(1)] + list(tp[:-1]))
    h = np.zeros(C.N_D)
    for t in range(1, C.N_D):
        h[t] = 0.97 * h[t - 1] + 0.15 * rng.normal()
    e = rng.normal(0, 0.6, C.N_D)
    rv = 1e-4 * np.exp(h + e)
    ft = 1e-4 * np.exp(h + 0.18)
    z = lambda s: np.exp(s * rng.normal(size=C.N_D))  # noqa: E731
    act = d >= pd.Timestamp(C.ACTIVE_FROM)
    refit = d.to_period("M").to_timestamp()
    lam = np.where(act, 0.01, 0.0)
    base = dict(d=d, t_plus=tp, rv=rv)
    F = {"main": ft * z(0.05)}
    F.update(abl=F["main"] * z(0.3), ctrl=F["main"] * z(0.02), rck=ft * z(0.3), rcd=ft * z(0.29), b1=ft * z(0.06))
    F.update(b1a=F["b1"] * np.exp(1e-4), b1d=ft * z(0.07))
    H = root / "data/regen/harj_struct"
    for p in (H / "R", H / "RD", H / "W1/A", H / "W1/B", root / "docs/otchety/harj_struct/W1/A", root / "docs/otchety/harj_struct/W1/B", root / "docs/otchety/harj_x1"):
        p.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(base, F=F["rck"], active=act, refit_R=refit, lam=lam)).to_parquet(H / "R/rck.parquet")
    pd.DataFrame(dict(base, F=F["rcd"])).to_parquet(H / "RD/rcd.parquet")
    pd.DataFrame(dict(base, F=F["main"], active=act, refit_R=refit, lam=np.where(act, 0.1, 0.0))).to_parquet(H / "W1/A/W1-A1.parquet")
    for i, k in (("W1-A1a", "abl"), ("W1-A1b", "ctrl")):
        pd.DataFrame(dict(base, F=F[k])).to_parquet(H / ("W1/A/%s.parquet" % i))
    for i, k in (("W1-B1", "b1"), ("W1-B1a", "b1a"), ("W1-B1d", "b1d")):
        pd.DataFrame(dict(base, F=F[k])).to_parquet(H / ("W1/B/%s.parquet" % i))
    rep = root / "docs/otchety/harj_struct/W1"
    for p in (H / "W1/C", rep / "C"):
        p.mkdir(parents=True, exist_ok=True)
    F.update(c1=ft * z(0.1), c1a=ft * z(0.12), c1m=_ql(rv, ft * z(0.2)))
    pd.DataFrame(dict(base, F=F["c1"])).to_parquet(H / "W1/C/W1-C1.parquet")
    pd.DataFrame(dict(base, F=F["c1a"])).to_parquet(H / "W1/C/W1-C1a.parquet")
    pd.DataFrame(dict(base, loss=F["c1m"])).to_parquet(H / "W1/C/W1-C1m.parquet")
    reg_c = dict(team="C", rows=[dict(id="W1-C1", name="синтетика C", status="кандидат на проверку (Ж-274)", abl="S-RCK"), dict(id="W1-C1a", name="контроль", status="контроль (не кандидат)"),
                                 dict(id="W1-C1m", name="диагностика", status="диагностика (не кандидат)")])
    (rep / "C/REG.json").write_text(json.dumps(reg_c, ensure_ascii=False), encoding="utf-8")
    reg_a = dict(team="A", card_sha256="0" * 64, rows=[dict(id="W1-A1", name="синтетика A", formula="f", params="p", status="кандидат на проверку (Ж-274)"),
                                                      dict(id="W1-A1a", name="абляция", formula="f", params="p", status="контроль (не кандидат)"),
                                                      dict(id="W1-A1b", name="контроль 2", formula="f", params="p", status="контроль (не кандидат)")])
    (rep / "A/REG.json").write_text(json.dumps(reg_a, ensure_ascii=False), encoding="utf-8")
    (rep / "B/REG.json").write_text(json.dumps(dict(team="B", rows=[dict(id="W1-B1", name="синтетика B", status="кандидат")]), ensure_ascii=False), encoding="utf-8")
    shutil.copy(Path(__file__).resolve().parents[2] / "docs/otchety/harj_struct/W1/W1_STAT_PLAN.md", rep / "W1_STAT_PLAN.md")
    k = dict(n=C.N_W1, n_base=C.N_BASE, n_wide=C.NW_W1, n_wide_base=C.NW_BASE)
    cp = {"S.RR.registered": dict(n=885, n_wide=3475), "S.ZZ.registered": dict(n=5000, n_wide=9000),
          "S.W1.A.registered": dict(k, rows=3, ids=["W1-A1", "W1-A1a", "W1-A1b"], reg_sha256=C.sha(rep / "A/REG.json")),
          "S.W1.B.registered": dict(k, rows=3, ids=["W1-B1", "W1-B1a", "W1-B1d"], roles={"W1-B1": "main", "W1-B1a": "abl", "W1-B1d": dict(role="var", base="S-RCD")}),
          "S.W1.C.registered": dict(k, rows=3, ids=["W1-C1", "W1-C1a", "W1-C1m"], reg_sha256=C.sha(rep / "C/REG.json"))}
    (root / "docs/otchety/harj_x1/CHECKPOINT.json").write_text(E._dump(cp), encoding="utf-8")
    (root / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("id,name,formula,params,status,registered_at\n", encoding="utf-8")
    ctl = {"K1": ft * z(0.5), "K2": ft * z(0.35), "K3": ft * z(0.36), "X1": ft * z(0.31), "W5-G": ft * z(0.3)}
    return dict(rv=rv, F=F, ctl=ctl, sha=C.dates_sha(d, tp))


def _same(a, b) -> bool:
    """Относительное совпадение (p бывают ~1e-20: абсолютный допуск был бы слеп)."""
    return bool(np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=1e-12, atol=0.0))


def _refuses(f) -> bool:
    try:
        f()
    except SystemExit:
        return True
    return False


def _known(bad: list) -> None:
    q = float(T.losses(np.array([1.0, 2.0, 4.0]), {"a": np.array([1.0, 1.0, 2.0])})["a"].mean())
    bad += [] if abs(q - 2 * (1 - np.log(2)) / 3) < 1e-15 else ["QLIKE на трёх точках %.17g" % q]
    got = S.holm_n(np.array([0.01, 0.04, 0.03]), 10)
    bad += [] if np.allclose(got, [0.1, 0.32, 0.27], rtol=0, atol=1e-15) else ["Холм [0,01; 0,04; 0,03], N = 10: %s" % got]


def _inputs(bad: list, ps, w, ctl) -> None:
    H, rep = ps.root / "data/regen/harj_struct/W1/A", ps.team_rep("A")
    load = lambda **k: C.load_inputs("A", ps, ctl, w["sha"], **k)  # noqa: E731
    src = H / "W1-A1b.parquet"
    a = pd.read_parquet(src)
    cases = []
    shutil.copy(src, H / "W1-A9.parquet")
    cases.append(("parquet без регистрации", _refuses(load)))
    (H / "W1-A9.parquet").unlink()
    src.rename(H / "W1-A1b.bak")
    cases.append(("id без parquet", _refuses(load)))
    (H / "W1-A1b.bak").rename(src)
    for name, f in (("rv на 1 ulp", lambda b: b.assign(rv=np.nextafter(b["rv"].to_numpy(), 1.0))), ("F ≤ 0", lambda b: b.assign(F=np.where(np.arange(len(b)) == 5, 0.0, b["F"]))),
                    ("F = NaN", lambda b: b.assign(F=np.where(np.arange(len(b)) == 9, np.nan, b["F"])))):
        f(a.copy()).to_parquet(src)
        cases.append((name, _refuses(load)))
    a.to_parquet(src)
    cases.append(("sha дат пакета на синтетике", _refuses(lambda: C.load_inputs("A", ps, ctl))))
    raw = (ps.ckpt).read_text(encoding="utf-8")
    cp = json.loads(raw)
    cp["S.W1.A.registered"].update(n=C.N_BASE + 3, n_wide=C.NW_BASE + 6)
    ps.ckpt.write_text(E._dump(cp), encoding="utf-8")
    cases.append(("последовательный N регистратора (885 + строки)", _refuses(load)))
    ps.ckpt.write_text(raw, encoding="utf-8")
    reg = (rep / "REG.json").read_text(encoding="utf-8")
    (rep / "REG.json").write_text(reg.replace("контроль 2", "контроль два"), encoding="utf-8")
    cases.append(("REG.json изменён после регистрации", _refuses(load)))
    two = json.loads(reg)
    two["rows"][2]["role"], two["rows"][1]["role"] = "abl", "abl"
    (rep / "REG.json").write_text(json.dumps(two, ensure_ascii=False), encoding="utf-8")
    cp["S.W1.A.registered"].update(n=C.N_W1, n_wide=C.NW_W1, reg_sha256=C.sha(rep / "REG.json"))
    ps.ckpt.write_text(E._dump(cp), encoding="utf-8")
    cases.append(("два abl", _refuses(load)))
    (rep / "REG.json").write_text(reg, encoding="utf-8")
    ps.ckpt.write_text(raw, encoding="utf-8")
    bad += ["не отказано: %s" % n for n, ok in cases if not ok]
    print("self-test: отказы входов %d из %d" % (sum(ok for _, ok in cases), len(cases)))


def _numbers(bad: list, t: dict, inp: dict, w: dict) -> None:
    rv, F, st, tb = w["rv"], w["F"], t["stats"], t["table"].set_index("series")
    qm, qr = float(_ql(rv, F["main"]).mean()), float(_ql(rv, F["rck"]).mean())
    bad += [] if abs(tb.at["W1-A1", "qlike"] - qm) < 1e-15 else ["QLIKE main ≠ независимому"]
    bad += [] if abs(tb.at["W1-A1", "d_S-RCK_pct"] - 100 * (qm - qr) / qr) < 1e-12 else ["Δ к S-RCK ≠ независимому"]
    y = t["years"]
    c = y[(y["series"] == "W1-A1") & (y["base"] == "S-RCK") & (y["kind"] == "period")]["contrib_pct"].sum()
    bad += [] if abs(c - 100 * (qm - qr) / qr) < 1e-10 else ["Σ вкладов периодов %.15g ≠ Δ" % c]
    m = st[st["kind"] == "main"]
    p = m["p_dm"].tolist()
    bad += [] if inp["N"] == C.N_W1 != inp["key"]["rows"] and (m["n_holm"] == C.N_W1).all() else ["N Холма не из своего ключа (933)"]
    bad += [] if _same(m["p_holm_N"], _holm(p, C.N_W1)) else ["p Холма N ≠ независимому при N = 933"]
    bad += [] if _same(m["p_holm_Nwide"], _holm(p, C.NW_W1)) else ["p Холма N_wide ≠ независимому"]
    bad += [] if not _same(m["p_holm_N"], _holm(p, len(p))) and not _same(m["p_holm_N"], _holm(p, 5000)) else ["p Холма N неотличим от N = строкам / максимуму по ключам"]
    two = m[m["hypothesis"].isin(["H-A1", "H-A2"])]
    bad += [] if _same(two["p_holm_wave"], _holm(two["p_dm"].tolist(), 12)) and not _same(two["p_holm_wave"], _holm(two["p_dm"].tolist(), 2)) else ["Холм волны ≠ m = 12"]
    v2 = E._r(st, "H-A2")["verdict"]
    bad += [] if v2.startswith("лучше S-RCK; подтверждено") else ["H-A2 на явном выигрыше: %s" % v2]
    bad += [] if list(m["hypothesis"]) == ["H-A1", "H-A2", "H-A1c1"] and tuple(m["base"]) == ("W1-A1a", "S-RCK", "W1-A1b") else ["семейство A: %s" % list(zip(m["hypothesis"], m["base"]))]
    ch = t["change"].set_index(["pair", "key"])
    bad += [] if np.isnan(ch.at[("W1-A1|W1-A1a", "n_months"), "value"]) and np.isfinite(ch.at[("W1-A1|S-RCK", "n_months"), "value"]) else ["месяцы λ*: «нет данных» без колонок не соблюдено"]


def _cycle(bad: list, ps, w, ctl) -> None:
    r = E.write_team("A", ps, ctl, w["sha"])
    h0 = E.tree_hash(ps)
    b = E.check(["A"], ps, ctl, w["sha"])
    bad += ["check A до ключа: %s" % b] if b else []
    bad += [] if E.tree_hash(ps) == h0 else ["--check изменил файлы"]
    E.commit("A", ps, now="15.11.2026 00:00:00", controls=ctl, sha_want=w["sha"])
    cp = C.read_cp(ps.ckpt)
    bad += [] if C.eval_key("A") in cp and cp[C.eval_key("A")]["n_holm"] == C.N_W1 else ["ключ S.W1.A.eval не записан или N ≠ 933"]
    bad += [] if _refuses(lambda: E.commit("A", ps, controls=ctl, sha_want=w["sha"])) else ["повторный --commit не отказан"]
    bad += [] if _refuses(lambda: E.write_team("A", ps, ctl, w["sha"])) else ["--team после ключа не отказан"]
    bad += [] if _refuses(lambda: E.commit("A", ps, status=E.VERIFIED, controls=ctl, sha_want=w["sha"])) else ["«проверено» без VERIFY.md не отказано"]
    b = E.check(["A"], ps, ctl, w["sha"])
    bad += ["check A после ключа: %s" % b] if b else []
    p = ps.team_rep("A") / "EVAL_TABLE.csv"
    s = p.read_text(encoding="utf-8")
    p.write_text(s.replace("W1-A1,", "W1-A1 ,", 1), encoding="utf-8")
    bad += [] if E.check(["A"], ps, ctl, w["sha"]) else ["порча EVAL_TABLE не поймана"]
    p.write_text(s, encoding="utf-8")
    (ps.team_rep("A") / "VERIFY.md").write_text("синтетика\n", encoding="utf-8")
    E.commit("A", ps, status=E.VERIFIED, now="15.11.2026 00:00:01", controls=ctl, sha_want=w["sha"])
    E.commit("D", ps, status="дубль", note="синтетический дубль", now="15.11.2026 00:00:02")
    sm = pd.read_csv(ps.summary, dtype=str, keep_default_na=False)
    bad += [] if list(sm["status"]) == [E.PRELIM, E.VERIFIED, "дубль"] and tuple(sm.columns) == E.SUMMARY_COLS and sm.at[2, "qlike"] == "" else ["сводная: %s" % list(sm["status"])]
    bad += [] if not E.check(None, ps, ctl, w["sha"]) else ["check всех после цикла"]
    rb = E.write_team("B", ps, ctl, w["sha"])
    ch = rb["t"]["change"].set_index(["pair", "key"])
    f = ch.at[("W1-B1|W1-B1a", "formulation"), "text"]
    bad += [] if f == "алгоритмы почти не меняют прогноз" else ["правило изменения при x = 10⁻⁴: %s" % f]
    mb = rb["t"]["stats"]
    bad += [] if "H-Bv1" in set(mb["hypothesis"]) and E._r(mb, "H-Bv1")["base"] == "S-RCD" else ["var B с базой S-RCD не в семействе"]
    _archival(bad, ps, w, ctl)
    _numbers(bad, r["t"], r["inp"], w)


def _archival(bad: list, ps, w, ctl) -> None:
    """П1: абляция — архивный S-RCK (H-C1 ≡ H-C2 — одна строка), diag с колонкой loss — в таблице, не в семействе."""
    rc = E.write_team("C", ps, ctl, w["sha"])
    t = rc["t"]
    m = t["stats"][t["stats"]["kind"] == "main"]
    bad += [] if list(m["hypothesis"]) == ["H-C1", "H-C1c1"] and T.hx(t["fam"]) == ("H-C1", "H-C1") and m.iloc[0]["base"] == "S-RCK" else ["семейство C (П1): %s" % list(m["hypothesis"])]
    bad += [] if "W1-C1m" not in set(t["stats"]["series"]) and "S-RCK" not in set(t["stats"][t["stats"]["kind"] == "reference"]["base"]) else ["diag или ref к S-RCK в статистике C"]
    tb = t["table"].set_index("series")
    bad += [] if tb.at["W1-C1m", "role"] == "диагностика (не прогноз)" and abs(tb.at["W1-C1m", "qlike"] - float(np.mean(w["F"]["c1m"]))) < 1e-15 and np.isnan(tb.at["W1-C1m", "lo90_S-RCK"]) else ["строка diag в таблице C"]
    bad += [] if t["change"]["pair"].nunique() == 1 else ["пары изменения C: %s" % t["change"]["pair"].unique()]
    sr = E.summary_row(t, rc["inp"], E.PRELIM, "now", "x")
    bad += [] if sr["abl_d_pct"] == sr["d_srck_pct"] and sr["abl_p_holm_n"] == sr["srck_p_holm_n"] else ["сводная C: абляция ≠ строке S-RCK"]


def _real(bad: list) -> None:
    ps = C.Paths()
    rk = pd.read_parquet(ps.rck)
    bad += [] if C.dates_sha(rk["d"], rk["t_plus"]) == (C.T_SHA, C.P_SHA) and len(rk) == C.N_D else ["sha дат реального rck ≠ пакету"]
    F = dict(C.real_controls(rk), **{"S-RCK": C.frame("S-RCK", ps.rck, rk)["F"], "S-RCD": C.frame("S-RCD", ps.rcd, rk)["F"]})
    q = {k: float(T.losses(rk["rv"].to_numpy(float), {k: np.asarray(v, float)})[k].mean()) for k, v in F.items()}
    off = {k: q[k] for k in PACKAGE_Q if round(q[k], 6) != PACKAGE_Q[k]}
    bad += ["QLIKE контролей ≠ пакету: %s" % off] if off else []
    print("self-test: реальные контроли (только чтение) %s" % ", ".join("%s %.6f" % (k, q[k]) for k in PACKAGE_Q))


def self_test() -> list:
    bad: list = []
    _known(bad)
    with tempfile.TemporaryDirectory(dir=os.environ.get("W1_TMP") or None) as td:
        root = Path(td)
        w = _world(root)
        ps = C.Paths(root)
        ctl = lambda rk: w["ctl"]  # noqa: E731
        _inputs(bad, ps, w, ctl)
        _cycle(bad, ps, w, ctl)
    _real(bad)
    return bad


# ---------------- W2 (`W2_STAT_PLAN.md`, версия 2): `--wave W2 --self-test` ----------------
K2 = dict(n=981, n_base=933, n_wide=3667, n_wide_base=3571)


def _w2_world(root: Path) -> dict:
    rng = np.random.default_rng(11)
    tp = pd.bdate_range("2018-01-04", periods=C.N_D)
    d = pd.DatetimeIndex([tp[0] - pd.offsets.BDay(1)] + list(tp[:-1]))
    h = np.zeros(C.N_D)
    for t in range(1, C.N_D):
        h[t] = 0.97 * h[t - 1] + 0.15 * rng.normal()
    rv = 1e-4 * np.exp(h + rng.normal(0, 0.6, C.N_D))
    ft = 1e-4 * np.exp(h + 0.18)
    z = lambda s: np.exp(s * rng.normal(size=C.N_D))  # noqa: E731
    base = dict(d=d, t_plus=tp, rv=rv)
    H, rep = root / "data/regen/harj_struct", root / "docs/otchety/harj_struct/W2"
    for p in [H / "R", H / "RD", H / "W1/A", root / "docs/otchety/harj_x1"] + [H / "W2" / x for x in "GHIJ"] + [rep / x for x in "GHIJ"]:
        p.mkdir(parents=True, exist_ok=True)
    F = dict(rck=ft * z(0.3), rcd=ft * z(0.29), w1a=ft * z(0.2))
    pd.DataFrame(dict(base, F=F["rck"])).to_parquet(H / "R/rck.parquet")
    pd.DataFrame(dict(base, F=F["rcd"])).to_parquet(H / "RD/rcd.parquet")
    pd.DataFrame(dict(base, F=F["w1a"])).to_parquet(H / "W1/A/W1-A1.parquet")
    runs = np.vstack([ft * z(0.06) for _ in range(3)])
    F["I11"] = np.exp(np.log(runs).mean(axis=0))
    F.update(Iadd=ft * z(0.12), I10=ft * z(0.2), I01=ft * z(0.22), I00=ft * z(0.3), P11=ft * z(0.1), P10=ft * z(0.2), P01=ft * z(0.2), P00=ft * z(0.3))
    F.update(G1=ft * z(0.05), Gab=ft * z(0.2), Gax=ft * z(0.45))
    F["Gc"] = F["G1"] * (1 + 1e-6)
    F.update(H1=ft * z(0.1), H1a=ft * z(0.2), H1x=ft * z(0.15), J1=ft * z(0.1), J1a=ft * z(0.2), J1r=ft * z(0.18))
    upd = (np.arange(C.N_D) % 200 == 0).astype(int)
    put = lambda x, i, **k: pd.DataFrame(dict(base, F=F[i], **k)).to_parquet(H / "W2" / x / (i + ".parquet"))  # noqa: E731
    put("I", "I11", **{"F_s%d" % s: runs[s] for s in range(3)})
    for i in ("Iadd", "I10", "I01", "I00", "P11", "P10", "P01", "P00"):
        put("I", i)
    for i in ("G1", "Gab", "Gax", "Gc"):
        put("G", i)
    for i in ("H1", "H1a", "H1x"):
        put("H", i)
    put("J", "J1", upd=upd)
    for i in ("J1a", "J1r"):
        put("J", i)
    r = lambda i, role, **k: dict(id=i, name="синтетика " + i, formula="f", params="p", status="кандидат" if role == "main" else "контроль", role=role, **k)  # noqa: E731
    reg = {"I": dict(team="I", factors=["динамика", "медленное"], rows=[r("I11", "main", cell="11", seeds=[0, 1, 2], combine="geo"), r("Iadd", "abl", cell="add", kind="retrain"),
                                                                       r("I10", "fac", cell="10"), r("I01", "fac", cell="01"), r("I00", "fac", cell="00", part="har"),
                                                                       r("P11", "fac", cell="11", set="pre"), r("P10", "fac", cell="10", set="pre"), r("P01", "fac", cell="01", set="pre"), r("P00", "fac", cell="00", set="pre", part="ml")]),
           "G": dict(team="G", rows=[r("G1", "main"), r("Gab", "abl", kind="off", part="mod"), r("Gax", "ablx", kind="retrain"), r("Gc", "ctrl")]),
           "H": dict(team="H", rows=[r("H1", "main", aux=True), r("H1a", "abl", kind="off"), r("H1x", "ctrl", part="aux")]),
           "J": dict(team="J", rows=[r("J1", "main"), r("J1a", "abl", kind="off"), r("J1r", "refit")])}
    cp = {"S.W1.A.registered": dict(n=933, n_wide=3571), "S.ZZ.registered": dict(n=5000, n_wide=9000)}
    for x, g in reg.items():
        (rep / x / "REG.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
        ids = [q["id"] for q in g["rows"]]
        cp["S.W2.%s.registered" % x] = dict(K2, rows=len(ids), ids=ids, reg_sha256=C.sha(rep / x / "REG.json"))
    shutil.copy(Path(__file__).resolve().parents[2] / "docs/otchety/harj_struct/W2/W2_STAT_PLAN.md", rep / "W2_STAT_PLAN.md")
    (root / "docs/otchety/harj_x1/CHECKPOINT.json").write_text(E._dump(cp), encoding="utf-8")
    (root / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("id,name,formula,params,status,registered_at\n", encoding="utf-8")
    ctl = {"K1": ft * z(0.5), "K2": ft * z(0.35), "K3": ft * z(0.36), "X1": ft * z(0.31), "W5-G": ft * z(0.3)}
    return dict(rv=rv, F=F, ctl=ctl, sha=C.dates_sha(d, tp), reg=reg, runs=runs, upd=upd)


def _w2_refusals(bad: list, ps, w, ctl) -> None:
    rep, cpp = ps.rep, ps.ckpt
    raw = cpp.read_text(encoding="utf-8")
    load = lambda x: C.load_inputs(x, ps, ctl, w["sha"])  # noqa: E731

    def case(x, edit_rows=None, edit_key=None, edit_top=None, edit_parquet=None):
        g = json.loads(json.dumps(w["reg"][x]))
        if edit_rows:
            edit_rows(g["rows"])
        if edit_top:
            edit_top(g)
        p = rep / x / "REG.json"
        old = p.read_text(encoding="utf-8")
        p.write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
        cp = json.loads(raw)
        k = cp["S.W2.%s.registered" % x]
        k.update(reg_sha256=C.sha(p), ids=[q["id"] for q in g["rows"]], rows=len(g["rows"]))
        if edit_key:
            edit_key(k)
        cpp.write_text(E._dump(cp), encoding="utf-8")
        pq, keep = None, None
        if edit_parquet:
            pq = ps.team_dir(x) / ("%s.parquet" % edit_parquet[0])
            keep = pq.read_bytes()
            edit_parquet[1](pd.read_parquet(pq)).to_parquet(pq)
        try:
            return _refuses(lambda: load(x))
        finally:
            p.write_text(old, encoding="utf-8")
            cpp.write_text(raw, encoding="utf-8")
            if pq is not None:
                pq.write_bytes(keep)

    def setf(i, **kv):
        return lambda rows: [q.update(kv) for q in rows if q["id"] == i]

    cases = [("I без факторного плана", case("I", lambda rows: [q.pop("cell", None) for q in rows] and [q.update(set="") for q in rows])),
             ("H с архивной абляцией", case("H", lambda rows: [q.update(abl="S-RCK") for q in rows if q["id"] == "H1"] and [q.update(role="ctrl", kind="") for q in rows if q["id"] == "H1a"])),
             ("J без refit", case("J", setf("J1r", role="ctrl"))),
             ("G без ablx", case("G", setf("Gax", role="ctrl"))),
             ("abl и ablx одного вида", case("G", setf("Gax", kind="off"))),
             ("I: абляция не add", case("I", lambda rows: [q.update(role="fac") for q in rows if q["id"] == "Iadd"] and [q.update(role="abl", kind="retrain") for q in rows if q["id"] == "I00"])),
             ("повтор клетки", case("I", setf("I01", cell="10"))),
             ("aux без строки part = aux", case("H", setf("H1x", part=""))),
             ("abl без kind", case("J", setf("J1a", kind=""))),
             ("ключ с N W1 (933 / 3571)", case("J", edit_key=lambda k: k.update(n=933, n_base=885, n_wide=3571, n_wide_base=3475))),
             ("ключ с последовательным N (933 + строки)", case("J", edit_key=lambda k: k.update(n=936))),
             ("rows 13 > 12", case("J", edit_key=lambda k: k.update(rows=13, ids=k["ids"] + ["z%d" % i for i in range(10)]))),
             ("лучший seed вместо объединения", case("I", edit_parquet=("I11", lambda a: a.assign(F=a["F_s0"])))),
             ("seeds K = 2", case("I", setf("I11", seeds=[0, 1]))),
             ("нет factors", case("I", edit_top=lambda g: g.pop("factors")))]
    fac_g = lambda cell_abl: (lambda rows: [q.update(cell="11", c00="S-RCK") for q in rows if q["id"] == "G1"] and [q.update(cell=cell_abl) for q in rows if q["id"] == "Gab"]  # noqa: E731
                              and [q.update(role="fac", cell="10") for q in rows if q["id"] == "Gc"])
    top = lambda g: g.update(factors=["порядок", "перенос"])  # noqa: E731
    cases.append(("G: abl в клетке 11", case("G", fac_g("11"), edit_top=top)))
    bad += ["W2 не отказано: %s" % n for n, ok in cases if not ok]
    ok_g = not case("G", fac_g("01"), edit_top=top)          # план W2 разд. 2: abl G — клетка 01 (порядок разрушен, перенос сохранён) допустима
    bad += [] if ok_g else ["W2 отказано: G с abl в клетке 01 (план разд. 2 допускает)"]
    print("self-test W2: отказы входов %d из %d; G с abl в клетке 01 принят: %s" % (sum(ok for _, ok in cases), len(cases), ok_g))


def _w2_numbers(bad: list, ps, w, ctl) -> None:
    rv, F = w["rv"], w["F"]
    rI = E.write_team("I", ps, ctl, w["sha"])
    t, inp = rI["t"], rI["inp"]
    st, tb = t["stats"], t["table"].set_index("series")
    m = st[st["kind"] == "main"]
    q = {k: float(_ql(rv, F[k]).mean()) for k in ("I11", "Iadd", "I10", "I01", "I00", "rck", "w1a")}
    i_ind = 100 * (q["I11"] - q["I10"] - q["I01"] + q["I00"]) / q["I00"]
    hi = E._r(st, "H-Ii")
    bad += [] if abs(hi["delta_pct"] - i_ind) < 1e-10 and hi["base"] == T.INTER and np.isnan(hi["p_spa_c"]) and "суммы отдельных эффектов" in hi["verdict"] else ["H-Ii: %s / %s" % (hi["delta_pct"], i_ind)]
    want = ["H-I1", "H-I2", "H-IK2", "H-IK3", "H-If0", "H-If1", "H-If2", "H-If3", "H-If4", "H-Is", "H-Ii"]
    if {"H-IK2", "H-IK3"} <= set(m["hypothesis"]):
        k2 = E._r(st, "H-IK2")
        dm = S.dm_nw(_ql(rv, w["ctl"]["K2"]), _ql(rv, F["I11"]), 8)
        bad += [] if abs(k2["mean_d"] - dm["mean_d"]) < 1e-15 and abs(k2["se_nw"] - abs(dm["mean_d"] / dm["stat"])) < 1e-15 and abs(k2["p_dm"] - dm["p_one"]) < 1e-15 else ["H-IK2: mean_d / se_nw / p ≠ независимому DM"]
        bad += [] if k2["verdict10"].startswith("против K2: номинально") and "ref|I11|K2" not in set(st["hypothesis"]) else ["H-IK2: verdict10 / справочная строка K2"]
    else:
        bad.append("H-IK2 / H-IK3 нет в семействе (Ж-277)")
        return
    _boost_known(bad)
    bases = dict(zip(m["hypothesis"], m["base"]))
    bad += [] if list(m["hypothesis"]) == want and bases["H-I1"] == "Iadd" and bases["H-If0"] == "I00" else ["семейство I: %s" % list(zip(m["hypothesis"], m["base"]))]
    p = m["p_dm"].tolist()
    bad += [] if _same(m["p_holm_N"], _holm(p, 981)) and not _same(m["p_holm_N"], _holm(p, 933)) and (m["n_holm"] == 981).all() else ["Холм I ≠ N = 981"]
    two = m[m["hypothesis"].isin(["H-I1", "H-I2"])]
    bad += [] if _same(two["p_holm_wave"], _holm(two["p_dm"].tolist(), 8)) and (m["m_wave"] == 8).all() else ["Холм волны W2 ≠ m = 8"]
    fa = t["factorial"]
    fm = fa[fa["set"] == "основной"].set_index("quantity")["value_pct"]
    a, b = 100 * (q["I10"] - q["I00"]) / q["I00"], 100 * (q["I01"] - q["I00"]) / q["I00"]
    ok = abs(fm["a: только фактор 1"] - a) < 1e-12 and abs(fm["b: только фактор 2"] - b) < 1e-12 and abs(fm["I: взаимодействие"] - i_ind) < 1e-10
    ok = ok and abs(fm["J11: совместный"] - (a + b + i_ind)) < 1e-10 and abs(fm["a + b: сумма отдельных"] - (a + b)) < 1e-12 and abs(fm["s: простая сумма (модель)"] - 100 * (q["Iadd"] - q["I00"]) / q["I00"]) < 1e-12
    bad += [] if ok and set(fa["set"]) == {"основной", "pre"} and (fa.loc[fa["set"] == "pre", "label"] == "справочно").all() else ["факторная таблица I"]
    bad += [] if abs(tb.at["I11", "d_%s_pct" % C.W1A] - 100 * (q["I11"] - q["w1a"]) / q["w1a"]) < 1e-12 else ["Δ к W1-A"]
    qr = np.array([float(_ql(rv, f).mean()) for f in w["runs"]])
    bad += [] if tb.at["I11", "runs_k"] == 3 and abs(tb.at["I11", "qlike_runs_sd"] - qr.std(ddof=1)) < 1e-15 and tb.at["Iadd", "runs_k"] == 0 else ["разброс запусков I11"]
    bl = t["blocks"]
    g = bl[bl["hypothesis"] == "H-I1"]
    bad += [] if len(g) == 18 and int(g["n"].iloc[-1]) == 56 and abs(g["contrib_pct"].sum() - 100 * (q["I11"] - q["Iadd"]) / q["Iadd"]) < 1e-10 else ["блоки I"]
    ref = st[st["kind"] == "reference"]
    bad += [] if "ref|I11|%s" % C.W1A in set(ref["hypothesis"]) and E._r(st, "H-I2")["base"] == "S-RCK" else ["W1-A не в справочных строках I"]


def _boost_known(bad: list) -> None:
    """Ж-277 (разд. 3а): известные ответы чтения на 10 % — раздельно K2 / K3 / после поправки; «лучше обоих» только при обоих на одном уровне."""
    def st(r2, r3):
        return pd.DataFrame([dict(kind="main", hypothesis="H-Z%s" % k, delta_pct=dl, p_dm=p, p_holm_N=ph, verdict10=T.verdict10(k, dl, p, ph)[0], lack=T.verdict10(k, dl, p, ph)[1])
                             for k, (dl, p, ph) in (("K2", r2), ("K3", r3))])
    cases = [(((-1.0, 0.05, 0.5), (-1.0, 0.2, 1.0)), "не «лучше обоих»", ("подтверждения после учёта поиска", "устойчивости ежедневных разностей")),
             (((-1.0, 0.01, 0.08), (-1.0, 0.02, 0.09)), "обоих бустингов на 10 %: номинально, после поправки на поиск", ("—", "—")),
             (((-1.0, 0.01, 0.08), (-1.0, 0.02, 0.5)), "обоих бустингов на 10 %: номинально", ("—", "подтверждения после учёта поиска")),
             (((0.5, 0.9, 1.0), (-1.0, 0.01, 0.05)), "не «лучше обоих»", ("среднего выигрыша", "—"))]
    for (r2, r3), want, lack in cases:
        s = st(r2, r3)
        txt = T.boost_text(s, "Z")[4]
        bad += [] if want in txt and tuple(s["lack"]) == lack and (want != "обоих бустингов на 10 %: номинально" or "после поправки" not in txt.split("обоих бустингов")[1]) else ["чтение на 10 %%: %s → %s" % ((r2, r3), txt)]


def _w2_cycle(bad: list, ps, w, ctl) -> None:
    w1a = ps.w1a.read_bytes()
    h0 = E.tree_hash(ps)
    b = E.check(["I"], ps, ctl, w["sha"])
    bad += ["check W2 I до ключа: %s" % b] if b else []
    bad += [] if E.tree_hash(ps) == h0 else ["--wave W2 --check изменил файлы"]
    E.commit("I", ps, now="16.11.2026 00:00:00", controls=ctl, sha_want=w["sha"])
    cp = C.read_cp(ps.ckpt)
    k = cp.get("S.W2.I.eval", {})
    bad += [] if k.get("n_holm") == 981 and k.get("m_wave") == 8 and k.get("v") == "w2-eval-1" and set(k.get("hyp", {})) == {"H-I1", "H-I2", "H-IK2", "H-IK3", "H-Ii"} and len(k.get("outputs", {})) == 6 else ["ключ S.W2.I.eval: %s" % {a: k.get(a) for a in ("n_holm", "m_wave", "v")}]
    bad += [] if "S.W1.I.eval" not in cp and not any(a.startswith("S.W1.") and a.endswith(".eval") for a in cp) else ["ключ записан в W1"]
    bad += [] if _refuses(lambda: E.commit("I", ps, controls=ctl, sha_want=w["sha"])) else ["повторный --commit W2 не отказан"]
    bad += [] if _refuses(lambda: E.write_team("I", ps, ctl, w["sha"])) else ["--team W2 после ключа не отказан"]
    for x in ("G", "H", "J"):
        E.write_team(x, ps, ctl, w["sha"])
        E.commit(x, ps, now="16.11.2026 00:00:0%d" % "GHJ".index(x), controls=ctl, sha_want=w["sha"])
    sm = pd.read_csv(ps.summary, dtype=str, keep_default_na=False)
    bad += [] if tuple(sm.columns) == E.SUMMARY_COLS2 and (sm["v"] == "w2-summary-1").all() and (sm["st_indep"] == "не проводилась").all() and list(sm["team"]) == ["I", "G", "H", "J"] else ["сводная W2: %s" % list(sm.columns)[-6:]]
    s = sm.set_index("team")
    bad += [] if "абляция переобучением хуже S-RCK" in s.at["G", "st_mech"] and "Gc: вырожден (≈ main" in s.at["G", "remarks"] and "Gax: абляция переобучением хуже S-RCK" in s.at["G", "remarks"] else ["G: статус механизма / замечания: %s | %s" % (s.at["G", "st_mech"], s.at["G", "remarks"])]
    bad += [] if s.at["I", "st_gain"].startswith("численно лучше W1-A") and s.at["I", "runs"].startswith("3 запусков") and "I:" in s.at["I", "factorial"] else ["I: прирост / запуски / факторы: %s | %s" % (s.at["I", "st_gain"], s.at["I", "runs"])]
    bad += [] if "вклад HAR-J-части" in s.at["H", "remarks"] and "вклад HAR-J-части" not in s.at["I", "remarks"] else ["замечание об абляции частей"]
    tj = E.compute(C.load_inputs("J", ps, ctl, w["sha"]))
    bl = tj["blocks"]
    g = bl[bl["hypothesis"] == "H-J1"]
    ub = [float(w["upd"][i * 126:(i + 1) * 126].sum()) for i in range(18)]
    bad += [] if g["upd_in"].tolist() == ub and np.isnan(g["upd_prev"].iloc[0]) and g["upd_prev"].iloc[1:].tolist() == ub[:-1] and "H-J3" in set(bl["hypothesis"]) else ["блоки J: upd"]
    bad += [] if "после блоков с обновлением" in s.at["J", "blocks"] else ["сводная J: блоки после обновления"]
    bad += [] if not E.check(None, ps, ctl, w["sha"]) else ["--wave W2 --check всех после цикла"]
    p = ps.team_rep("I") / "EVAL_FACTORIAL.csv"
    txt = p.read_text(encoding="utf-8")
    p.write_text(txt.replace("основной", "основн0й", 1), encoding="utf-8")
    bad += [] if E.check(["I"], ps, ctl, w["sha"]) else ["порча EVAL_FACTORIAL не поймана"]
    p.write_text(txt, encoding="utf-8")
    bad += [] if ps.w1a.read_bytes() == w1a else ["W1-A1.parquet изменён"]


K3W = dict(n=1005, n_base=981, n_wide=3715, n_wide_base=3667)
AMP = 0.4


def _w3_world(root: Path) -> dict:
    rng = np.random.default_rng(23)
    tp = pd.bdate_range("2018-01-04", periods=C.N_D)
    d = pd.DatetimeIndex([tp[0] - pd.offsets.BDay(1)] + list(tp[:-1]))
    h = np.zeros(C.N_D)
    for t in range(1, C.N_D):
        h[t] = 0.97 * h[t - 1] + 0.15 * rng.normal()
    rv = 1e-4 * np.exp(h + rng.normal(0, 0.6, C.N_D))
    ft = 1e-4 * np.exp(h + 0.18)
    z = lambda s: np.exp(s * rng.normal(size=C.N_D))  # noqa: E731
    base = dict(d=d, t_plus=tp, rv=rv)
    H, rep = root / "data/regen/harj_struct", root / "docs/otchety/harj_struct/W3"
    for p in [H / "R", H / "RD", H / "W1/A", root / "docs/otchety/harj_x1"] + [H / "W3" / x for x in "KLMN"] + [rep / x for x in "KLMN"]:
        p.mkdir(parents=True, exist_ok=True)
    F = dict(rck=ft * z(0.3), rcd=ft * z(0.29), w1a=ft * z(0.2))
    pd.DataFrame(dict(base, F=F["rck"])).to_parquet(H / "R/rck.parquet")
    pd.DataFrame(dict(base, F=F["rcd"])).to_parquet(H / "RD/rcd.parquet")
    pd.DataFrame(dict(base, F=F["w1a"])).to_parquet(H / "W1/A/W1-A1.parquet")
    F["M1"] = np.exp((1 - AMP) * np.log(F["rck"]) + AMP * np.log(F["w1a"]))
    F.update(Kp1=ft * z(0.1), Kp1a=ft * z(0.2), Kp1c=ft * z(0.25), L1=ft * z(0.1), L1a=ft * z(0.15), N1=ft * z(0.1), N1a=ft * z(0.2), N1x=ft * z(0.3))
    put = lambda x, i: pd.DataFrame(dict(base, F=F[i])).to_parquet(H / "W3" / x / (i + ".parquet"))  # noqa: E731
    for x, ids in (("K", ("Kp1", "Kp1a", "Kp1c")), ("L", ("L1", "L1a")), ("M", ("M1",)), ("N", ("N1", "N1a", "N1x"))):
        for i in ids:
            put(x, i)
    r = lambda i, role, **k: dict(id=i, name="синтетика " + i, formula="f", params="p", status="кандидат" if role == "main" else "контроль", role=role, **k)  # noqa: E731
    reg = {"K": dict(team="K", rows=[r("Kp1", "main"), r("Kp1a", "abl", kind="retrain", part="ml"), r("Kp1c", "ctrl", part="har")]),
           "L": dict(team="L", rows=[r("L1", "main"), r("L1a", "abl", kind="off")]),
           "M": dict(team="M", rows=[r("M1", "main", abl="S-RCK", abl1=C.W1A, amp=AMP, amp_form="geo")]),
           "N": dict(team="N", rows=[r("N1", "main"), r("N1a", "abl", kind="retrain"), r("N1x", "ablx", kind="off")])}
    cp = {"S.W2.G.registered": dict(n=981, n_wide=3667), "S.ZZ.registered": dict(n=5000, n_wide=9000)}
    for x, g in reg.items():
        (rep / x / "REG.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
        ids = [q["id"] for q in g["rows"]]
        cp["S.W3.%s.registered" % x] = dict(K3W, rows=len(ids), ids=ids, reg_sha256=C.sha(rep / x / "REG.json"))
    shutil.copy(Path(__file__).resolve().parents[2] / "docs/otchety/harj_struct/W3/W3_STAT_PLAN.md", rep / "W3_STAT_PLAN.md")
    (root / "docs/otchety/harj_x1/CHECKPOINT.json").write_text(E._dump(cp), encoding="utf-8")
    (root / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("id,name,formula,params,status,registered_at\n", encoding="utf-8")
    ctl = {"K1": ft * z(0.5), "K2": ft * z(0.35), "K3": ft * z(0.36), "X1": ft * z(0.31), "W5-G": ft * z(0.3)}
    return dict(rv=rv, F=F, ctl=ctl, sha=C.dates_sha(d, tp), reg=reg)


def _w3_refusals(bad: list, ps, w, ctl) -> None:
    rep, cpp = ps.rep, ps.ckpt
    raw = cpp.read_text(encoding="utf-8")

    def case(x, edit_rows=None, edit_key=None, edit_parquet=None):
        g = json.loads(json.dumps(w["reg"][x]))
        if edit_rows:
            edit_rows(g["rows"])
        p = rep / x / "REG.json"
        old = p.read_text(encoding="utf-8")
        p.write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
        cp = json.loads(raw)
        k = cp["S.W3.%s.registered" % x]
        k.update(reg_sha256=C.sha(p), ids=[q["id"] for q in g["rows"]], rows=len(g["rows"]))
        if edit_key:
            edit_key(k)
        cpp.write_text(E._dump(cp), encoding="utf-8")
        pq = keep = None
        if edit_parquet:
            pq = ps.team_dir(x) / ("%s.parquet" % edit_parquet[0])
            keep = pq.read_bytes()
            edit_parquet[1](pd.read_parquet(pq)).to_parquet(pq)
        try:
            return _refuses(lambda: C.load_inputs(x, ps, ctl, w["sha"]))
        finally:
            p.write_text(old, encoding="utf-8")
            cpp.write_text(raw, encoding="utf-8")
            if pq is not None:
                pq.write_bytes(keep)

    def setf(i, **kv):
        return lambda rows: [q.update(kv) for q in rows if q["id"] == i]

    pit = lambda a: a.assign(a=np.full(len(a), AMP))  # noqa: E731
    cases = [("M: amp = 1", case("M", setf("M1", amp=1.0)), True), ("M: amp = 0", case("M", setf("M1", amp=0)), True),
             ("M: F сдвинут на 1e-9 относительно интерполяции", case("M", edit_parquet=("M1", lambda a: a.assign(F=a["F"] * (1 + 1e-9)))), True),
             ("M: другая амплитуда (0,5 вместо 0,4)", case("M", setf("M1", amp=0.5)), True), ("M: форма lin вместо geo", case("M", setf("M1", amp_form="lin")), True),
             ("M: abl1 = abl", case("M", setf("M1", abl1="S-RCK")), True), ("M: abl1 не контроль", case("M", setf("M1", abl1="ZZ")), True),
             ("M: amp = pit без колонки a", case("M", setf("M1", amp="pit")), True),
             ("M: amp = pit с колонкой a = 0,4 — принимается", case("M", setf("M1", amp="pit"), edit_parquet=("M1", pit)), False),
             ("K: архивная абляция", case("K", lambda rows: [q.update(abl="S-RCK") for q in rows if q["id"] == "Kp1"] and [q.update(role="ctrl", kind="") for q in rows if q["id"] == "Kp1a"]), True),
             ("K: abl без kind", case("K", setf("Kp1a", kind="")), True), ("K: id = имя контроля K1", case("K", setf("Kp1c", id="K1")), True), ("L: cell в W3", case("L", setf("L1", cell="11")), True),
             ("L: роль fac в W3", case("L", setf("L1a", role="fac")), True), ("N: abl и ablx одного вида", case("N", setf("N1x", kind="retrain")), True),
             ("ключ с N W2 (981 / 3667)", case("L", edit_key=lambda k: k.update(n=981, n_base=933, n_wide=3667, n_wide_base=3571)), True),
             ("rows 7 > 6", case("L", edit_key=lambda k: k.update(rows=7, ids=k["ids"] + ["z%d" % i for i in range(5)])), True)]
    bad += ["W3: %s — %s" % (n, "не отказано" if want else "отказано") for n, got, want in cases if got != want]
    print("self-test W3: отказы / приём входов %d из %d" % (sum(got == want for _, got, want in cases), len(cases)))


def _w3_numbers_cycle(bad: list, ps, w, ctl) -> None:
    rv, F = w["rv"], w["F"]
    rM = E.write_team("M", ps, ctl, w["sha"])
    st = rM["t"]["stats"]
    m = st[st["kind"] == "main"]
    bases = dict(zip(m["hypothesis"], m["base"]))
    bad += [] if list(m["hypothesis"]) == ["H-M1", "H-M1x", "H-MK2", "H-MK3"] and bases["H-M1"] == "S-RCK" and bases["H-M1x"] == C.W1A and T.hx(rM["t"]["fam"]) == ("H-M1", "H-M1") else ["семейство M: %s" % bases]
    bad += [] if "ref|M1|%s" % C.W1A not in set(st["hypothesis"]) else ["M: W1-A продублирован справочной строкой"]
    p = m["p_dm"].tolist()
    bad += [] if _same(m["p_holm_N"], _holm(p, 1005)) and not _same(m["p_holm_N"], _holm(p, 981)) and (m["n_holm"] == 1005).all() and (m["m_wave"] == 8).all() else ["Холм M ≠ N = 1005"]
    q = {k: float(_ql(rv, F[k]).mean()) for k in ("M1", "rck", "w1a")}
    bad += [] if abs(E._r(st, "H-M1x")["delta_pct"] - 100 * (q["M1"] - q["w1a"]) / q["w1a"]) < 1e-12 and abs(E._r(st, "H-M1")["delta_pct"] - 100 * (q["M1"] - q["rck"]) / q["rck"]) < 1e-12 else ["Δ M к амплитудам"]
    bad += [] if len(rM["t"]["factorial"]) == 0 else ["факторная таблица в W3 не пуста"]
    h0 = E.tree_hash(ps)
    b = E.check(["M"], ps, ctl, w["sha"])
    bad += ["check W3 M до ключа: %s" % b] if b else []
    bad += [] if E.tree_hash(ps) == h0 else ["--wave W3 --check изменил файлы"]
    E.commit("M", ps, now="16.11.2026 00:00:00", controls=ctl, sha_want=w["sha"])
    for x in ("K", "L", "N"):
        E.write_team(x, ps, ctl, w["sha"])
        E.commit(x, ps, now="16.11.2026 00:00:0%d" % "KLN".index(x), controls=ctl, sha_want=w["sha"])
    cp = C.read_cp(ps.ckpt)
    k = cp.get("S.W3.M.eval", {})
    bad += [] if k.get("n_holm") == 1005 and k.get("v") == "w3-eval-1" and set(k.get("hyp", {})) == {"H-M1", "H-M2", "H-M1x", "H-MK2", "H-MK3"} and not any(a.startswith(("S.W1.", "S.W2.")) and a.endswith(".eval") for a in cp) else ["ключ S.W3.M.eval: %s" % {a: k.get(a) for a in ("n_holm", "v")}]
    bad += [] if _refuses(lambda: E.commit("M", ps, controls=ctl, sha_want=w["sha"])) else ["повторный --commit W3 не отказан"]
    sm = pd.read_csv(ps.summary, dtype=str, keep_default_na=False)
    s = sm.set_index("team")
    bad += [] if tuple(sm.columns) == E.SUMMARY_COLS2 and (sm["v"] == "w3-summary-1").all() and list(sm["team"]) == ["M", "K", "L", "N"] and (sm["factorial"] == "").all() else ["сводная W3: %s" % list(sm["v"])]
    bad += [] if "амплитуда" in s.at["M", "st_mech"] or s.at["M", "st_mech"] == "не поддержан" else ["M: st_mech %s" % s.at["M", "st_mech"]]
    bad += [] if s.at["K", "boost"] and "K2" in s.at["K", "boost"] and s.at["K", "k2_p_raw"] != "" else ["K: чтение против бустингов"]
    bad += [] if not E.check(None, ps, ctl, w["sha"]) else ["--wave W3 --check всех после цикла"]


def self_test_w3() -> list:
    bad: list = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("W1_TMP") or None) as td:
        root = Path(td)
        w = _w3_world(root)
        ps = C.Paths(root, wave="W3")
        ctl = lambda rk: w["ctl"]  # noqa: E731
        _w3_refusals(bad, ps, w, ctl)
        _w3_numbers_cycle(bad, ps, w, ctl)
    return bad


# ---------------- волны из плана (Wk, k ≥ 4; `W4_STAT_PLAN.md` разд. 5): `--wave Wk --self-test` ----------------
def _plan_parse(bad: list, wv) -> None:
    """Разбор машинных строк: исходный текст даёт ту же волну; пропуск строки, база ≠ N предыдущей, кривой OPT, имя сохранённого = контроль — отказ."""
    text = (C.ROOT / "docs/otchety/harj_struct" / wv.name / ("%s_STAT_PLAN.md" % wv.name)).read_text(encoding="utf-8")
    prev = C.wave_of("W%d" % (int(wv.name[1:]) - 1))
    w2 = C.plan_wave(wv.name, text, prev)
    bad += [] if (w2.n, w2.nw, w2.teams, w2.saved, w2.m_wave, w2.srck_ref, w2.rmax) == (wv.n, wv.nw, wv.teams, wv.saved, wv.m_wave, wv.srck_ref, wv.rmax) else ["повторный разбор плана ≠ волне"]
    n = wv.name
    muts = [("нет строки N", re.sub(r"^%s-N:.*$" % n, "", text, flags=re.M)), ("две строки TEAMS", text + "\n%s-TEAMS: Z\n" % n),
            ("база ≠ N предыдущей", re.sub(r"^(%s-N: base_n=)(\d+)" % n, lambda m: m.group(1) + str(int(m.group(2)) - 1), text, flags=re.M)),
            ("OPT srck=maybe", re.sub(r"^(%s-OPT:.*)srck=\w+" % n, r"\1srck=maybe", text, flags=re.M)),
            ("сохранённый ряд с именем контроля", re.sub(r"^(%s-SAVED: )\S+?=" % n, r"\1K2=", text, flags=re.M)),
            ("rmax > res", re.sub(r"^(%s-N:.*rmax=)\d+" % n, lambda m: m.group(1) + "999", text, flags=re.M))]
    got = [(nm, _refuses(lambda t=t: C.plan_wave(n, t, prev))) for nm, t in muts]
    bad += ["план %s: не отказано: %s" % (n, nm) for nm, ok in got if not ok]
    print("self-test %s: разбор плана — отказы %d из %d" % (n, sum(ok for _, ok in got), len(got)))


def _plan_world(root: Path, wv) -> dict:
    rng = np.random.default_rng(31)
    x = wv.teams[0]
    tp = pd.bdate_range("2018-01-04", periods=C.N_D)
    d = pd.DatetimeIndex([tp[0] - pd.offsets.BDay(1)] + list(tp[:-1]))
    hh = np.zeros(C.N_D)
    for t in range(1, C.N_D):
        hh[t] = 0.97 * hh[t - 1] + 0.15 * rng.normal()
    rv = 1e-4 * np.exp(hh + rng.normal(0, 0.6, C.N_D))
    ft = 1e-4 * np.exp(hh + 0.18)
    z = lambda s: np.exp(s * rng.normal(size=C.N_D))  # noqa: E731
    base = dict(d=d, t_plus=tp, rv=rv)
    H, rep = root / "data/regen/harj_struct", root / "docs/otchety/harj_struct" / wv.name
    for p in (H / "R", H / "RD", H / wv.name / x, rep / x, root / "docs/otchety/harj_x1"):
        p.mkdir(parents=True, exist_ok=True)
    F = dict(rck=ft * z(0.3), rcd=ft * z(0.29))
    pd.DataFrame(dict(base, F=F["rck"])).to_parquet(H / "R/rck.parquet")
    pd.DataFrame(dict(base, F=F["rcd"])).to_parquet(H / "RD/rcd.parquet")
    for k, (nm, rel, _) in enumerate(wv.saved):
        F[nm] = ft * z(0.2 + 0.01 * k)
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(dict(base, F=F[nm])).to_parquet(root / rel)
    s0, s1 = (wv.saved[0][0], wv.saved[-1][0]) if len(wv.saved) >= 2 else (wv.saved[0][0], "S-RCK")
    i = {k: x + k for k in ("m", "c", "50", "x")}
    F[i["50"]] = np.sqrt(F[s0] * (F[s1] if s1 != "S-RCK" else F["rck"]))
    F.update({i["c"]: ft * z(0.15), i["m"]: ft * z(0.08), i["x"]: ft * z(0.2)})
    for v in i.values():
        pd.DataFrame(dict(base, F=F[v])).to_parquet(H / wv.name / x / (v + ".parquet"))
    r = lambda q, role, **k: dict(id=q, name="синтетика " + q, formula="f", params="p", status="кандидат" if role == "main" else "контроль", role=role, **k)  # noqa: E731
    g = dict(team=x, rows=[r(i["m"], "main"), r(i["c"], "abl", kind="retrain", part="ml", vs=[i["50"]]), r(i["50"], "var", base=[s0, s1]), r(i["x"], "ctrl", part="har")])
    (rep / x / "REG.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
    prev = C.wave_of("W%d" % (int(wv.name[1:]) - 1))
    cp = {"S.%s.Z.registered" % prev.name: dict(n=prev.n, n_wide=prev.nw), "S.ZZ.registered": dict(n=5000, n_wide=9000),
          "S.%s.%s.registered" % (wv.name, x): dict(n=wv.n, n_base=wv.n_base, n_wide=wv.nw, n_wide_base=wv.nw_base, rows=4, ids=[q["id"] for q in g["rows"]], reg_sha256=C.sha(rep / x / "REG.json"))}
    shutil.copy(C.ROOT / "docs/otchety/harj_struct" / wv.name / ("%s_STAT_PLAN.md" % wv.name), rep / ("%s_STAT_PLAN.md" % wv.name))
    (root / "docs/otchety/harj_x1/CHECKPOINT.json").write_text(E._dump(cp), encoding="utf-8")
    (root / "docs/otchety/harj_x1/ALL_TRIALS.csv").write_text("id,name,formula,params,status,registered_at\n", encoding="utf-8")
    ctl = {"K1": ft * z(0.5), "K2": ft * z(0.35), "K3": ft * z(0.36), "X1": ft * z(0.31), "W5-G": ft * z(0.3)}
    return dict(rv=rv, F=F, ctl=ctl, sha=C.dates_sha(d, tp), reg=g, ids=i, s=(s0, s1), x=x)


def _plan_refusals(bad: list, ps, w, ctl, wv) -> None:
    x, i = w["x"], w["ids"]
    p, raw = ps.team_rep(x) / "REG.json", ps.ckpt.read_text(encoding="utf-8")

    def case(edit_rows=None, edit_key=None):
        g = json.loads(json.dumps(w["reg"]))
        if edit_rows:
            edit_rows(g["rows"])
        old = p.read_text(encoding="utf-8")
        p.write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
        cp = json.loads(raw)
        k = cp["S.%s.%s.registered" % (wv.name, x)]
        k.update(reg_sha256=C.sha(p))
        if edit_key:
            edit_key(k)
        ps.ckpt.write_text(E._dump(cp), encoding="utf-8")
        try:
            return _refuses(lambda: C.load_inputs(x, ps, ctl, w["sha"]))
        finally:
            p.write_text(old, encoding="utf-8")
            ps.ckpt.write_text(raw, encoding="utf-8")

    def setf(q, **kv):
        return lambda rows: [r.update(kv) for r in rows if r["id"] == q]

    cases = [("архивная абляция", case(lambda rows: [r.update(abl="S-RCK") for r in rows if r["id"] == i["m"]] and [r.update(role="ctrl", kind="") for r in rows if r["id"] == i["c"]])),
             ("abl без kind", case(setf(i["c"], kind=""))), ("vs к неизвестной базе", case(setf(i["c"], vs=["ZZ"]))), ("vs к самому себе", case(setf(i["c"], vs=[i["c"]]))),
             ("список баз у ctrl", case(setf(i["x"], base=[w["s"][0]]))), ("vs у main", case(setf(i["m"], vs=[w["s"][0]]))), ("пустой список баз", case(setf(i["50"], base=[]))),
             ("cell в волне из плана", case(setf(i["m"], cell="11"))), ("ключ с N предыдущей волны", case(edit_key=lambda k: k.update(n=wv.n_base, n_base=wv.n_base - wv.res))),
             ("rows > rmax", case(edit_key=lambda k: k.update(rows=wv.rmax + 1, ids=k["ids"] + ["z%d" % q for q in range(wv.rmax + 1 - 4)])))]
    bad += ["%s не отказано: %s" % (wv.name, n) for n, ok in cases if not ok]
    print("self-test %s: отказы входов %d из %d" % (wv.name, sum(ok for _, ok in cases), len(cases)))


def _plan_numbers_cycle(bad: list, ps, w, ctl, wv) -> None:
    x, i, (s0, s1), rv, F = w["x"], w["ids"], w["s"], w["rv"], w["F"]
    r = E.write_team(x, ps, ctl, w["sha"])
    st = r["t"]["stats"]
    m = st[st["kind"] == "main"]
    want = ["H-%s1" % x] + ([] if wv.srck_ref else ["H-%s2" % x]) + ["H-%sK2" % x, "H-%sK3" % x, "H-%s1c1" % x, "H-%s:%s|%s" % (x, i["c"], i["50"]), "H-%s:%s|%s" % (x, i["50"], s0), "H-%s:%s|%s" % (x, i["50"], s1)]
    bad += [] if list(m["hypothesis"]) == want else ["семейство %s: %s" % (wv.name, list(m["hypothesis"]))]
    p = m["p_dm"].tolist()
    bad += [] if _same(m["p_holm_N"], _holm(p, wv.n)) and not _same(m["p_holm_N"], _holm(p, wv.n_base)) and (m["n_holm"] == wv.n).all() and (m["m_wave"] == wv.m_wave).all() else ["Холм %s ≠ N = %d" % (wv.name, wv.n)]
    q = {k: float(_ql(rv, F[k]).mean()) for k in (i["50"], s0)}
    h = E._r(st, "H-%s:%s|%s" % (x, i["50"], s0))
    bad += [] if abs(h["delta_pct"] - 100 * (q[i["50"]] - q[s0]) / q[s0]) < 1e-12 and h["base"] == s0 else ["Δ 50/50 к %s" % s0]
    ref = set(st.loc[st["kind"] == "reference", "hypothesis"])
    need = {"ref|%s|%s" % (i["m"], b) for b in [s[0] for s in wv.saved] + (["S-RCK"] if wv.srck_ref else [])}
    bad += [] if need <= ref else ["справочные строки %s: нет %s" % (wv.name, sorted(need - ref))]
    tb = r["t"]["table"]
    bad += [] if all("d_%s_pct" % s[0] in tb for s in wv.saved) else ["Δ к сохранённым рядам в EVAL_TABLE"]
    h0 = E.tree_hash(ps)
    b = E.check([x], ps, ctl, w["sha"])
    bad += ["check %s до ключа: %s" % (wv.name, b)] if b else []
    bad += [] if E.tree_hash(ps) == h0 else ["--check %s изменил файлы" % wv.name]
    E.commit(x, ps, now="16.11.2026 00:00:00", controls=ctl, sha_want=w["sha"])
    k = C.read_cp(ps.ckpt).get("S.%s.%s.eval" % (wv.name, x), {})
    hyp = set(k.get("hyp", {}))
    bad += [] if k.get("v") == wv.v and k.get("n_holm") == wv.n and set(want) <= hyp and (("H-%s2" % x) not in hyp) == wv.srck_ref else ["ключ %s: %s / %s" % (wv.name, k.get("v"), sorted(hyp))]
    bad += [] if _refuses(lambda: E.commit(x, ps, controls=ctl, sha_want=w["sha"])) else ["повторный --commit %s не отказан" % wv.name]
    sm = pd.read_csv(ps.summary, dtype=str, keep_default_na=False)
    ok = tuple(sm.columns) == E.SUMMARY_COLS2 and (sm["v"] == wv.summary_v).all() and len(sm) == 1
    ok = ok and (sm.at[0, "srck_verdict"].startswith("справочно") if wv.srck_ref else sm.at[0, "srck_verdict"] != "")
    bad += [] if ok else ["сводная %s" % wv.name]
    bad += [] if not E.check(None, ps, ctl, w["sha"]) else ["--check %s всех после цикла" % wv.name]


def self_test_plan(name: str) -> list:
    bad: list = []
    wv = C.wave_of(name)
    _plan_parse(bad, wv)
    with tempfile.TemporaryDirectory(dir=os.environ.get("W1_TMP") or None) as td:
        root = Path(td)
        w = _plan_world(root, wv)
        ps = C.Paths(root, wave=name)
        ctl = lambda rk: w["ctl"]  # noqa: E731
        _plan_refusals(bad, ps, w, ctl, wv)
        _plan_numbers_cycle(bad, ps, w, ctl, wv)
    ps = C.Paths(wave=name)
    rk = pd.read_parquet(ps.rck)
    for nm, rel, q0 in wv.saved:
        q = float(_ql(rk["rv"].to_numpy(float), C.frame(nm, ps.root / rel, rk)["F"].to_numpy(float)).mean())
        bad += [] if round(q, 6) == q0 else ["QLIKE %s %.6f ≠ %.6f" % (nm, q, q0)]
        print("self-test %s: реальный %s (только чтение) QLIKE %.6f" % (name, nm, q))
    return bad


def self_test_w2() -> list:
    bad: list = []
    with tempfile.TemporaryDirectory(dir=os.environ.get("W1_TMP") or None) as td:
        root = Path(td)
        w = _w2_world(root)
        ps = C.Paths(root, wave="W2")
        ctl = lambda rk: w["ctl"]  # noqa: E731
        _w2_refusals(bad, ps, w, ctl)
        _w2_numbers(bad, ps, w, ctl)
        _w2_cycle(bad, ps, w, ctl)
    ps = C.Paths(wave="W2")
    rk = pd.read_parquet(ps.rck)
    a = C.frame(C.W1A, ps.w1a, rk)
    q = float(_ql(rk["rv"].to_numpy(float), a["F"].to_numpy(float)).mean())
    bad += [] if round(q, 6) == C.W1A_Q else ["QLIKE W1-A1 %.6f ≠ %.6f" % (q, C.W1A_Q)]
    print("self-test W2: реальный W1-A1 (только чтение) QLIKE %.6f" % q)
    return bad
