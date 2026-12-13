"""AB, тестировщик Т-А2: помощники для `tests/test_s18_dab_rule*.py` и `tests/test_s18_dab_reg*.py` (тестов в этом файле нет).
- `world()` — игрушечный мир (172 строки, 8 месяцев; `s18_dab_helpers.toy`), Y = синтетика над F(0,75, 0,75), метка `drg_rule.labels(Y)`, честный `build`, ссылка (W9, DRe, RG) в нейтральной точке.
- `mp()` — MIN_POOL = 20 для игрушки (и в `months`, и в `walk`: оба читают `dab_core.MIN_POOL` при вызове).
- `indep_labels` — НЕЗАВИСИМАЯ реализация метки «верх» (RV сессии d > квантиль 2/3 RV пар с t⁺ < d, ≥ 60 пар), `drg_rule` не вызывается.
- `mkroot`, `registered_root`, `tree`, `dump` — временная копия корня (CHECKPOINT, ALL_TRIALS, CARD, STAT_PLAN, REG, ADMIT) в scratchpad; боевые файлы не читаются и не пишутся.
- `rmutant`, `caught` — копия `dab_rule.py` / `dab_reg.py` (вместе с `dab_core.py`) в scratchpad с заменами; число вхождений якоря ≠ 1 — RuntimeError (ошибка теста).
Seeds тестов: 49900…49999."""
from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import s18_dab_helpers as H

from models_v2.s18 import dab_core as C
from models_v2.s18 import dab_reg as G
from models_v2.s18 import dab_rule as R
from models_v2.s18 import drg_rule as GR

ROOT, S18, CAUGHT = H.ROOT, H.S18, H.CAUGHT
SCR2 = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/ta2")
NOW, T_UE, TFMT = "24.11.2026 12:00:00", "23.11.2026 20:00:00", "%d.%m.%Y %H:%M:%S"
_W, _N = {}, [0]
guard = H.guard


def mp():
    return H.min_pool(C, 20)


def world() -> dict:
    if "w" not in _W:
        T = H.toy(49901)
        with mp():
            Ms = C.months(T["Dw"], T["Dd"], T["cf"])
            c = Ms[0]["ctx"]
            d, tp, Y = c["d"], c["tp"], H.toy_Y(T, 49903)
            top = GR.labels(d, tp, Y)["top"]
            p0 = C.path(Ms, top)
            D = dict(d=d, tp=tp, rv=Y, W9=p0["W"], DRe=p0["DRe"], RG=p0["F"], ell=top)
            fr = R.build(d, tp, Y, Ms, ref=D)
        _W["w"] = dict(T=T, Ms=Ms, d=d, tp=tp, Y=Y, top=top, D=D, fr=fr, Ref=H.Ref(T["Dw"], T["Dd"], T["cf"], top))
    return _W["w"]


def zero_x(kind, pr):
    return np.zeros(2 if kind == "j" else 1)


def indep_labels(d, tp, rv) -> np.ndarray:
    """Метка «верх»: пара k с t⁺_k = d_i и k < i (RV сессии d), история — пары с t⁺ < d_i, их ≥ 60; «верх» ⇔ RV_d > np.quantile(история, 2/3) строго."""
    d, tp, rv = np.asarray(d, "datetime64[ns]"), np.asarray(tp, "datetime64[ns]"), np.asarray(rv, float)
    out = np.zeros(len(d), bool)
    for i in range(len(d)):
        k = [j for j in range(i) if tp[j] == d[i]]
        hist = [rv[j] for j in range(len(d)) if tp[j] < d[i]]
        if k and len(hist) >= 60:
            out[i] = bool(rv[k[0]] > np.quantile(np.array(hist), 2.0 / 3.0))
    return out


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def dump(cp: dict) -> str:
    return json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False)


def tree(root) -> dict:
    return {str(p.relative_to(root)): sha(p) for p in sorted(Path(root).rglob("*")) if p.is_file()}


def newroot(tag: str = "r") -> Path:
    (SCR2 / "roots").mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=tag + "_", dir=SCR2 / "roots"))


def mkroot(admit: bool = True, reg: bool = True, tail_rows: int = 0, base_n: int = 1101, no_final_nl: bool = False) -> Path:
    """Временная копия корня до регистрации: CHECKPOINT (S.UE.registered n = 1101, n_wide = 3959; ключ-приманка S.ZZ.registered n = 2000 раньше UE), ALL_TRIALS.csv (7 строк), CARD, STAT_PLAN, REG.json, ADMIT.json."""
    r = newroot()
    x1, doc = r / "docs/otchety/harj_x1", r / "docs/otchety/harj_struct/DRE/AB"
    x1.mkdir(parents=True)
    doc.mkdir(parents=True)
    cp = {"S.UE.registered": dict(registered_at=T_UE, n=base_n, n_wide=3959, rows=4), "S.ZZ.registered": dict(registered_at="01.11.2026 10:00:00", n=2000, n_wide=9000),
          "S.RG.registered": dict(registered_at="22.11.2026 10:00:00", n=1097), "прочее": dict(x=[1, 2, 3])}
    (x1 / "CHECKPOINT.json").write_text(dump(cp), encoding="utf-8")
    rows = ["id,name,formula,params,status,registered_at"] + ["T%d,имя,формула,параметры,зарегистрирована,01.11.2026 10:00:00" % i for i in range(7 + tail_rows)]
    (x1 / "ALL_TRIALS.csv").write_text("\n".join(rows) + ("" if no_final_nl else "\n"), encoding="utf-8")
    (doc / "CARD.md").write_text("карточка\n", encoding="utf-8")
    (doc / "STAT_PLAN.md").write_text("план\n", encoding="utf-8")
    if reg:
        rr = [dict(id=i, name="имя " + i, formula="формула", params="параметры", status="разведочный", role=G.ROLES[i]) for i in R.IDS]
        (doc / "REG.json").write_text(json.dumps(dict(v="dab-reg-1", team="AB", card_sha256=sha(doc / "CARD.md"), rows=rr), ensure_ascii=False, indent=1), encoding="utf-8")
    if admit:
        (doc / "ADMIT.json").write_text(json.dumps(dict(v="dab-admit-1", admitted=True, fail={})), encoding="utf-8")
    return r


def paths(r: Path) -> dict:
    return dict(ck=r / "docs/otchety/harj_x1/CHECKPOINT.json", tr=r / "docs/otchety/harj_x1/ALL_TRIALS.csv", doc=r / "docs/otchety/harj_struct/DRE/AB",
                reg=r / "docs/otchety/harj_struct/DRE/AB/REG.json", admit=r / "docs/otchety/harj_struct/DRE/AB/ADMIT.json", out=r / "data/regen/harj_struct/DRE/AB")


def registered_root(**kw) -> Path:
    r = mkroot(**kw)
    G.register(r, NOW, write=True)
    return r


def edit_json(p: Path, f, indent=None, keep_format: bool = True) -> None:
    d = json.loads(p.read_text(encoding="utf-8"))
    f(d)
    p.write_text(dump(d) if keep_format else json.dumps(d, ensure_ascii=False, indent=indent), encoding="utf-8")


def refuses(fn, what: str = "") -> str:
    """Вызов обязан отказать SystemExit; иначе AssertionError."""
    try:
        fn()
    except SystemExit as e:
        return str(e)
    except Exception as e:                         # случайное исключение — не отказ по правилу
        raise AssertionError("не отказал по правилу (%s): %s" % (type(e).__name__, what)) from e
    raise AssertionError("не отказал: " + what)


def rmutant(pairs, tag: str, mod: str = "dab_rule"):
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if src.count(old) != 1:
            raise RuntimeError("якорь мутанта %s: %d вхождений: %r" % (tag, src.count(old), old))
        src = src.replace(old, new)
    _N[0] += 1
    dd = SCR2 / "mut" / ("%s_%d" % (tag, _N[0]))
    dd.mkdir(parents=True, exist_ok=True)
    shutil.copy(S18 / "dab_core.py", dd / "dab_core.py")
    f = dd / (mod + ".py")
    f.write_text(src, encoding="utf-8")
    sp = importlib.util.spec_from_file_location("ta2_%s_%d" % (tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    old = sys.argv
    sys.argv = ["x", "--ta2-import"]                # мутант без охраны `__main__` исполнит main при импорте: argv безопасный, SystemExit гасится
    try:
        sp.loader.exec_module(m)
    except SystemExit:
        pass
    finally:
        sys.argv = old
    return m


def caught(scen, pairs, tag: str, mod: str = "dab_rule") -> None:
    """Сценарий проходит на честном модуле и падает (AssertionError / SystemExit) на мутанте."""
    scen(importlib.import_module("models_v2.s18." + mod))
    m = rmutant(pairs, tag, mod)
    try:
        scen(m)
    except CAUGHT:
        return
    raise AssertionError("мутант %s не пойман" % tag)


@contextlib.contextmanager
def patched(mod, **kw):
    old = {k: getattr(mod, k) for k in kw}
    for k, v in kw.items():
        setattr(mod, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(mod, k, v)


def cli(mod_file, argv: list, root: Path | None = None, as_main: bool = True) -> tuple:
    """Исполнение файла модуля в отдельном процессе: as_main — под `__name__ == "__main__"` (CLI), иначе под другим именем (import без точки входа). -> (rc, stdout)."""
    import os
    env = dict(os.environ, W1_ROOT=str(root)) if root else dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    code = "import sys, runpy; sys.argv = ['x'] + %r; runpy.run_path(%r, run_name=%r)" % (argv, str(mod_file), "__main__" if as_main else "ta2_import")
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout
