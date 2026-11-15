"""W1-EVAL `--self-test` (`W1_STAT_PLAN.md`): известные ответы на синтетике во временном дереве (env `W1_TMP` — каталог для него) и сверка реальных контролей пакета; боевые файлы не пишет.
Проверяется: QLIKE (формула и через путь оценщика), Δ — независимым счётом, Σ вкладов периодов = Δ, Холм с N из СВОЕГО ключа (не максимум по ключам — приманка `S.ZZ.registered` n = 5000; не число строк; последовательный N регистратора отказан),
Холм волны m = 12, «подтверждено» на явном выигрыше, правило изменения прогноза («почти не меняют» при x = 10⁻⁴), отказы входов (parquet без регистрации, id без parquet, rv на 1 ulp, F ≤ 0, NaN, sha дат, REG.json после регистрации, два abl),
цикл `--team` → `--check` (только читает) → `--commit` (ключ до строки, повтор отказан, «проверено» только с VERIFY.md, порча таблицы ловится), реальные контроли: sha дат D_M и QLIKE S-RCK … K3 = пакету (6 знаков).
API: `self_test() -> list` замечаний (пусто — ok)."""
from __future__ import annotations

import json
import os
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
