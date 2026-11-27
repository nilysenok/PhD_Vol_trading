"""T1, цикл 2: закрытый перечень конфигураций (карточка C2_CARD разд. 3). База цикла B0 = FINAL1 = К1 + К5a. Расширений нет."""
from __future__ import annotations

PFX = "T1-C2-"
B0 = {"timing": "d0", "het": "fe"}  # итог цикла 1 (К1 + К5a)
EPS_J = 1e-6  # ε в ln(J + ε), К6e (карточка 3.2)

# ступень -> {id: (дельта к B0, база)}; K1r — против К0 (дельта задаёт cfg целиком, см. cfg_of)
K1 = {"K1r": ({"het": "pool"}, "K0")}
K7 = {"K7a": ({"est": "qlike"}, "B0")}
K4 = {**{f"K4-R{k}": ({"window": k}, "B0") for k in (1, 2, 3, 5)}, **{f"K4-EW{k}": ({"hl": k}, "B0") for k in (2, 4)}}
K6 = {f"K6{v}": ({"jump": f"k6{v}"}, "B0") for v in ("a", "e", "c", "d")}
STAGES = {"K1": K1, "K7": K7, "K4": K4, "K6": K6}
ORDER = ["K1", "K7", "K4", "K6"]  # порядок цепочки

REF = {"K0": {"timing": "dm1"}, "B0": dict(B0)}  # опорные ряды (cfg целиком)
DIAG = {  # id: (cfg целиком, пояснение)
    "K1m": ({"timing": "d0", "minp": True}, "К1 с окнами min_periods=1 (диагностика чувствительности, К0 — база)"),
    "B0m": ({**B0, "minp": True}, "K1m + К5a (диагностика)"),
    "K6x0": ({**B0, "jump": "none"}, "простой HAR без блока скачков над B0"),
    "D-K3c-B0": ({**B0, "k3": "c"}, "диагностика К3c над B0 (вне цепочки)"),
    "C-K3a-PIT": ({**B0, "k3": "c2016"}, "контроль: F = const по пулу 2016 над B0 (контроль К7; диагностика К3)"),
}
CTRL_STALE = {f"C-K4-R{k}": ({**B0, "window": k, "stale": True}, f"K4-R{k}") for k in (1, 2, 3, 5)}
CTRL_SHIFT = {f"C-K6{v}-sh": ({**B0, "jump": f"k6{v}", "shift_blk": True}, f"K6{v}") for v in ("a", "e", "c", "d")}
CTRL = {**CTRL_STALE, **CTRL_SHIFT}  # id: (cfg целиком, вариант, которому служит контролем)

SIMPLE = {"K4": ["K4-R5", "K4-R3", "K4-R2", "K4-R1", "K4-EW4", "K4-EW2"], "K6": ["K6a", "K6e", "K6d", "K6c"], "K7": ["K7a"]}


# Исправление дефекта кода (26.11, до выводов): первый расчёт K4-EW над К5a шёл без весов (t1.fit.fit('fe') их игнорирует; Δ = 0 ровно).
# Ряды `T1-C2-K4-EW2`, `T1-C2-K4-EW4` остаются в реестре и на диске как дефектные (не перезаписываются); считаются заново под новыми id.
RERUN = {"K4-EW2": "K4-EW2w", "K4-EW4": "K4-EW4w"}
DEFECTIVE = ["K4-EW2", "K4-EW4"]


def sid(var: str) -> str:
    """Суффикс id ряда варианта: исправленные EW — с буквой w."""
    return RERUN.get(var, var)


def cfg_of(stage: str, var: str) -> dict:
    """cfg варианта ступени: K1r — К1 против К0 (d0, пул); остальные — B0 + дельта."""
    delta = STAGES[stage][var][0]
    return {"timing": "d0", **delta} if stage == "K1" else {**B0, **delta}


def compose(on: dict) -> dict:
    """cfg цепочки: B0 + дельты принятых ступеней K7, K4, K6 (K1 уже в B0). on: {ступень: вариант}."""
    cfg = dict(B0)
    for st in ORDER[1:]:
        if on.get(st):
            cfg.update(STAGES[st][on[st]][0])
    return cfg


def phase_a_cfgs() -> dict:
    """Все id фазы А (суффикс -> cfg): опорные, ступени, диагностики, контроли. 27 id."""
    out = dict(REF)
    for st in STAGES:
        for v in STAGES[st]:
            out[v] = cfg_of(st, v)
    out.update({k: v[0] for k, v in DIAG.items()})
    out.update({k: v[0] for k, v in CTRL.items()})
    return out
