"""S-AC, лист AC-OR, дополнение Ж-272 (`S_AC_SPEC_ADD.md`): `--weak` (S-weak′: θ_T^or, ḡ_full, ḡ_A на настроечном наборе, подключ `weak` в `S.AC.OR`; предпроверка только печатается)
и `--check-iso` (A.G1: `ac_or` не обращается к обучению и проверочному набору; мутанты AC-M25 внутри проверки). Проверка только читает; `--weak` пишет один раз, прочие поля `S.AC.OR` не меняются."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
from models_v2.s18 import amd_guard as G

G.install()

import ast
import json
import sys
import time
from pathlib import Path

import numpy as np

from models_v2.s18 import ac_or as O
from models_v2.s18 import ac_world as AC

FORBID = {"walk2", "month2", "walk_variant", "fit_month", "choose", "fit_r", "fit"}
BANNED_MOD = {"al_rule", "al_tune", "al_syn", "r_walk", "am_walk", "am_run", "al_run", "ac_syn"}
BAD_MUT = {"AC-M25 walk2": "x = AR.walk2(ctx)\n", "AC-M25 fit": "x = CM.fit(V, 'CK', 1e-3)\n", "AC-M25 valid": "z = AC.z_of('valid', 0, 'cal')\n",
           "AC-M25 псевдоним": "f = AR.walk2\nf(ctx)\n", "AC-M25 getattr": "f = getattr(AR, 'walk2')\n", "AC-M25 импорт r_walk": "from models_v2.s18 import r_walk as RW\n",
           "AC-M25 importlib": "import importlib\nm = importlib.import_module('models_v2.s18.r_walk')\n"}


def scan(src: str) -> list:
    """Статика AST (только собственный код `ac_or`; транзитивное замыкание не проверяется: `al_world` законно импортирует `r_walk` — страхует динамическая проверка `dynamic`):
    любое упоминание имён обучения (вызов, атрибут, псевдоним, строка в `getattr`), `importlib`/`__import__`, импорт модулей обучения, обращение к набору "valid"."""
    bad = []
    for n in ast.walk(ast.parse(src)):
        if (isinstance(n, ast.Name) and n.id in FORBID | {"__import__", "importlib"}) or (isinstance(n, ast.Attribute) and n.attr in FORBID | {"import_module"}):
            bad.append("имя обучения/динамический импорт (стр. %d)" % n.lineno)
        if isinstance(n, ast.Constant) and n.value in FORBID | {"valid"}:
            bad.append("строка %r (стр. %d)" % (n.value, n.lineno))
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            names = [a.name.split(".")[-1] for a in n.names] + [(getattr(n, "module", "") or "").split(".")[-1]]
            bad += ["импорт %s (стр. %d)" % (m, n.lineno) for m in names if m in BANNED_MOD | {"importlib"}]
    return bad


def _boom(*a, **k):
    raise AssertionError("вызвана функция обучения")


def dynamic() -> list:
    """Динамика (A.G1, классы № 43/52/110): функции обучения подменены падающими, восстановление в `finally`; путь оракула и предпроверки на S-mem′, r = 0 (кэш обязан быть)."""
    from models_v2.s18 import al_rule, cm_model, r_loss, r_walk
    tg = [(al_rule, "walk2"), (al_rule, "month2"), (r_walk, "walk_variant"), (r_walk, "fit_month"), (r_walk, "choose"), (r_loss, "fit_r"), (cm_model, "fit")]
    old, bad = [getattr(m, k) for m, k in tg], []
    if not (O.OR_DIR / "mem_r0.npz").exists():
        return ["нет кэша mem_r0 для динамической проверки"]
    try:
        for m, k in tg:
            setattr(m, k, _boom)
        try:
            al_rule.walk2(None)
            bad.append("подмена не действует")
        except AssertionError:
            pass
        try:
            W, th = [O.world("mem", 0)], O.BASE["mem"][0]
            ta = O.theta_a(W, th)
            cand = {"theta_A": ta, "theta_star": np.asarray(th, float), "zero": np.zeros(6)}
            eb = {k: O.e_b(W, v) for k, v in cand.items()}
            O.precheck(np.array([eb["zero"][0], 2 * eb["zero"][0]]))
            O._check_min(W, cand, eb)
            O.nelder(W, ta, 8)
        except AssertionError as e:
            bad.append("путь оракула вызвал обучение: %s" % e)
    finally:
        for (m, k), f in zip(tg, old):
            setattr(m, k, f)
    return bad + ["не восстановлено %s" % k for (m, k), f in zip(tg, old) if getattr(m, k) is not f]


def check_iso() -> int:
    bad = []
    base = (Path(__file__).parent / "ac_or.py").read_text(encoding="utf-8")
    bad += ["ac_or.py: %s" % x for x in scan(base)]
    bad += ["мутант %s не пойман" % k for k, m in BAD_MUT.items() if not scan(base + "\n" + m)]
    bad += dynamic()
    if [c for c in AC.CALLS if c[0] != "tune"]:
        bad.append("журнал CALLS содержит не настроечный набор")
    print("A.G1:", "OK" if not bad else bad)
    return 1 if bad else 0


def weak() -> dict:
    from models_v2.s18 import ac_or_chk as K
    from models_v2.s18 import r_reg as RR
    if "weak" not in AC.SCEN:
        raise SystemExit("ac_or --weak: нет ac_world.SCEN['weak'] (его добавляет лист AC-CORE); ничего не записано")
    raw = RR.CKPT.read_text(encoding="utf-8")
    cp = json.loads(raw)
    if RR._dump(cp) != raw or K.KEY not in cp or "weak" in cp[K.KEY] or "S.AC.SYN" in cp:
        raise SystemExit("ac_or --weak: нужен ключ S.AC.OR без подключа weak, формат CHECKPOINT и отсутствие S.AC.SYN; ничего не записано")
    th, kind = AC.SCEN["weak"]
    t0, o = time.time(), O.theta_or(("weak", th, kind))
    p = O.precheck(o["g"])
    print("S-weak′ (диагностика, ничего не решает): θ_or %s, ḡ_full %.6f, нижняя 90 %% %.6f, предпроверка %s, ḡ_A %.6f, сошёлся %s" % (
        np.round(o["theta_or"], 3).tolist(), p["mean"], p["lo"], "пройдена" if p["ok"] else "не пройдена", float(np.mean(o["ea_A"])), o["converged"]), flush=True)
    if o["bad_calls"] or o["leaked"] or [c for c in AC.CALLS if c[0] != "tune"] or G.leaked():
        raise SystemExit("ac_or --weak: вызовы шума вне настроечного набора или чтения rv; ничего не записано")
    new = dict(cp)
    new[K.KEY] = dict(cp[K.KEY], weak=dict(name="weak", theta=[float(v) for v in o["th_star"]], noise=kind, theta_or=[float(v) for v in o["theta_or"]], g_full=p["mean"], g_full_lo90=p["lo"],
                      g_A=float(np.mean(o["ea_A"])), converged=o["converged"], precheck_ok=p["ok"], status="диагностика (Ж-272): замены и AC-DEC-0п от неё нет", seeds=list(AC.SEEDS["tune"]),
                      reps=O.NREP, written_at=RR.now_text(), wall_sec=time.time() - t0))
    if {k: v for k, v in new[K.KEY].items() if k != "weak"} != cp[K.KEY]:
        raise SystemExit("ac_or --weak: основные поля S.AC.OR изменились; ничего не записано")
    tmp = RR.CKPT.with_suffix(".json.tmp")
    tmp.write_text(RR._dump(new), encoding="utf-8")
    tmp.replace(RR.CKPT)
    return new[K.KEY]["weak"]


def main(a: list) -> int:
    if a == ["--weak"]:
        print("S.AC.OR.weak:", weak())
        return 0
    if a == ["--check-iso"]:
        return check_iso()
    print("usage: ac_or --weak | --check-iso")
    return 2


if __name__ == "__main__":
    raise SystemExit(O.main(sys.argv[1:]))
