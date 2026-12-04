"""LEST HJ5: контроли воспроизведения (гейты 1 и 2 задания). Считают только готовые ступени и вложение L1 при k = 9 в C1; результатов новых ступеней не создают.
(1) метрика: М17 готовых опорных рядов (база E2P6 + КЛ1, S1) совпадает с записанным до 1e-6; (2) S1 пересчитана этим же движком и совпала с записанным рядом до 1e-9, L1 при k = 9 ≡ C1;
(3) записанные ступени: КЛ по правилу (24) и М17 dev совпали с решениями листов UPR8/UPR11; (4) сырые ряды E2P6k0 и E1k0 на full дают `m17_full_raw` из FIX_h5.json. Расхождение — стоп и доклад."""
from __future__ import annotations

import json

from models_v2.gl3v.upr11 import harj as H11, spec as S11

from . import calc, spec as S, tab

TOL_METRIC, TOL_SERIES = 1e-6, 1e-9


def _dec(ver: str) -> dict:
    return json.loads(((S11.DOCS if ver == "11" else S.S8.DOCS) / "decisions_HJ5.json").read_text())


def _fix_raw() -> dict:
    return {v["series_id"]: v["m17_full_raw"] for v in json.loads((S.ROOT / "docs/otchety/gl3v/FIX/FIX_h5.json").read_text())["versions"] if "m17_full_raw" in v}


def metric(eng: calc.Engine) -> tuple:
    """М17 готовых рядов нашей функцией против записанных чисел (решения листов и FIX)."""
    d11, fix = _dec("11"), _fix_raw()
    base = {w: tab.m17_win(eng.final(S.BY_NAME["E2P6"], w), w) for w in ("dev", "full")}
    s1 = {w: tab.m17_win(calc.read_series(S11.series_path(S.CELL, "S1", w)), w) for w in ("dev", "full")}
    err = max(abs(base["dev"] - d11["base"]["m17"]["dev"]), abs(base["full"] - d11["base"]["m17"]["full"]),
              abs(s1["dev"] - next(s for s in d11["steps"] if s["id"] == "UPR11.HJ5.S1")["m17_dev"]), abs(s1["full"] - fix["UPR11.HJ5.S1"]))
    return err <= TOL_METRIC, f"база E2P6+КЛ1 dev {base['dev']:.6f} full {base['full']:.6f}; S1 dev {s1['dev']:.6f} full {s1['full']:.6f}; макс. расхождение {err:.2e} (допуск {TOL_METRIC:g})"


def reproduce(eng: calc.Engine, name: str, group: str, saved_id: str, k: int | None = None) -> tuple:
    """Ряд группы (при k — со сменой шага переоценки) этим кодом против сохранённого ряда листа UPR11: максимум |Δf| по dev и full."""
    cfg = S.cfg_of(group) if k is None else S.with_k(S.cfg_of(group), k)
    err = 0.0
    for w in ("dev", "full"):
        p = eng.panel(w)
        bad = calc.pit_problems(p, cfg.k)
        if bad:
            return False, f"{name}: {bad}"
        mine = calc.guard_dates(H11.series_of(cfg, w, p=p))
        err = max(err, calc.same_frames(mine, calc.read_series(S11.series_path(S.CELL, saved_id, w))))
    return err <= TOL_SERIES, f"{name}: макс. |Δf| {err:.2e} (допуск {TOL_SERIES:g}) на dev и full"


def recorded(eng: calc.Engine) -> tuple:
    """Записанные ступени: КЛ и М17 dev против решений листов."""
    d = {"11": _dec("11"), "8": _dec("8")}
    err, bad = 0.0, []
    for st in S.LADDER:
        if st.kind != "rec":
            continue
        rec = next(s for s in d[S.CAND_SRC[st.raw]]["steps"] if s["id"] == st.rid)
        got, m = eng.pick(st), tab.m17_win(eng.final(st, "dev"), "dev")
        err = max(err, abs(m - rec["m17_dev"]))
        if got != rec["kl"] or got != st.kl:
            bad.append(f"{st.name}: КЛ {got} против записанной {rec['kl']}")
    return not bad and err <= TOL_METRIC, f"{sum(s.kind == 'rec' for s in S.LADDER)} записанных ступеней: макс. |Δ М17 dev| {err:.2e}; {bad or 'КЛ совпали'}"


def raw_full(eng: calc.Engine) -> tuple:
    fix = _fix_raw()
    got = {g: tab.m17_win(eng.raw(g, "full"), "full") for g in ("E2P6", "E1")}
    want = {"E2P6": fix["T1S7.h5.Z.E2P6"], "E1": fix["T1c10.E1"]}
    err = max(abs(got[g] - want[g]) for g in got)
    return err <= TOL_METRIC, f"сырые E2P6k0/E1k0 full {got['E2P6']:.6f}/{got['E1']:.6f} против FIX {want['E2P6']:.6f}/{want['E1']:.6f}"


def run_all(eng: calc.Engine) -> dict:
    out = {"К1 метрика на готовых рядах": metric(eng), "К2 S1 пересчитана": reproduce(eng, "S1", "S1", "S1"), "К2 L1 при k = 9 ≡ C1": reproduce(eng, "L1(k=9)", "L1", "C1", 9),
           "К3 записанные ступени": recorded(eng), "К4 сырые ряды E2P6k0, E1k0 (full)": raw_full(eng)}
    return {k: ("ok: " if ok else "РАСХОЖДЕНИЕ: ") + t for k, (ok, t) in out.items()}


def failed(ctrl: dict) -> list:
    return [k for k, v in ctrl.items() if not v.startswith("ok")]
