"""AL-TUNE-T, тестировщик: общее для тестов листа (S_AL_SPEC разд. 5.4–5.5; GATES_AL N.G1–N.G3; GATES_AL_TUNE_T).
- `T()` — боевой `models_v2.s18.al_tune`; `make_F(sh)` — плоские числа повторов в формате `al_tune.derive` (e, efr, q по рядам AM, AMT и процедурам old, new);
  доля share_e (на уровне F) задаётся функцией `sh(scen, r, proc)`, остальные меры (F_fr, Q) — заведомо другие числа (контроль силы: подмена меры меняет ответ, № 184);
- `ell_ref` — независимая формула e: mean[F*/F − ln(F*/F) − 1] (разд. 5.4), без `r_loss.ell`;
- `stub_one(monkeypatch, mod)` — `one` без обучения: `AW.ctx` отдаёт название ряда, `AR.walk2` — заданные таблицы, `n1_check` — пусто.
Ничего не пишется в data/, docs/, реестр, CHECKPOINT (класс № 145)."""
import numpy as np

import test_s18_al_h as H

GS = {"mem": 0.0027506422160194213, "int": 0.009391501795834312}
KINDS = ("AM", "AMT")
SCENS = ("mem", "int", "null")


def T():
    return H.real("tune")


def unit(n: int = 16, k: int = 1) -> np.ndarray:
    """Ряд со средним 0 и с. о. (ddof = 1) ровно 1, не симметричный по повторам."""
    x = np.array([(-1.0) ** i * (1.0 + 0.1 * i) + 0.3 * k * (i % 3) for i in range(n)])
    x -= x.mean()
    return x / x.std(ddof=1)


def make_F(sh, nrep: int = 16, null_cost: float = 0.01) -> dict:
    F = {}
    for scen in SCENS:
        for r in range(nrep):
            f = {"n1m": 10.0, "n1t": 2.0, "n1c": 1.0}
            for kind in KINDS:
                f.update({"tf." + kind: 0.2, "chg." + kind: 0.1, "gam_c." + kind: 0.5, "gam_p." + kind: 0.4, "lam_0.1." + kind: 0.3})
            for proc in ("old", "new"):
                for m, shift in (("e", 0.0), ("efr", 0.7), ("q", -0.4)):
                    s = sh(scen, r, proc) + shift if scen != "null" else 0.0
                    base = 0.05 + (null_cost if scen == "null" and proc == "new" else 0.0)
                    f["%s.AM.%s" % (m, proc)] = base
                    f["%s.AMT.%s" % (m, proc)] = base + s * GS.get(scen, 0.0)
            F[(scen, r)] = f
    return F


def reset() -> None:
    """Конец модуля тестов (№ 185): сторож снят, `pandas.read_parquet` возвращён, кэши миров `al_world`/`amd_world` сброшены — иначе
    `test_s18_amd_world.py::test_mut_m1a_*` (ждёт реальных чтений x1/w5g/feat_*) после наших файлов не видит чтений и падает."""
    import sys
    H.restore()
    for n in ("al_world", "amd_world"):
        m = sys.modules.get("models_v2.s18." + n)
        if m is not None and hasattr(m, "_c"):
            m._c.clear()


def table(rows) -> dict:
    return {k: v for k, v, _ in rows}


def ell_ref(fs, f) -> np.ndarray:
    r = np.asarray(fs, float) / np.asarray(f, float)
    return r - np.log(r) - 1.0
