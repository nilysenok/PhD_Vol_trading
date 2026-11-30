"""Р8-ABL, лист ABL-0: единый перечень вариантов абляции гибрида (карточка `T4/ABL/ABL_CARD.md`, разд. 2–3): id, роль, слот, формула-описание, атомы сложности. Реестра и диска здесь нет.

Гибрид (релиз R11): h1 — HGT, h5 — F5s, h22 — HS22ss. Атом — самостоятельная модель-вход (leaf), корректирующий слой (layer) или деревья (trees). Сложность варианта — состав его атомов и число входов деревьев
(`n_atoms`, `n_leaf`, `n_layer`, `trees_leaves`); время обучения самостоятельных компонент здесь не измеряется (нет измерителя, `STAT/SLOZHNOST_V2.csv`), измеряется время счёта самой абляции (`calc`).
Роли: base — опора сравнения (не вариант); off — выключение компоненты; diag — выключение одного признака (диагностика вклада, не выбор); joint — совместное исключение признаков, прошедших правило (только h1)."""
from __future__ import annotations

HS = (1, 5, 22)
PREFIX = {h: f"T4ABLH{h}." for h in HS}
ATOMS = {  # атом -> (вид, описание)
    "HJ": ("leaf", "HAR-J FINAL h1 (`T1-FULL-FINAL`, 25 входов)"),
    "LGB1": ("leaf", "LightGBM h1 `T3c5.F2f` (канал L)"),
    "XG1": ("leaf", "XGBoost h1 `T2S5.S1` (канал X слоя LIN)"),
    "HC5": ("leaf", "HAR-C h5 (F⁰)"),
    "LGB5S4": ("leaf", "LightGBM h5 `T3S4.h5.S1` (15 входов, 250 деревьев)"),
    "LGB5R2": ("leaf", "LightGBM h5 `T3S2.R2` (23 входа, 3 зерна; в ℓ5 деревьев h1)"),
    "XG22": ("leaf", "XGBoost h22 `T2S4.Kc`"),
    "LGB22": ("leaf", "LightGBM h22 `T3c3.F3`"),
    "KL_HJ": ("layer", "КЛ1 над HAR-J h1"),
    "KL_HC5": ("layer", "КЛ1 над HAR-C h5"),
    "KL_LGB5S4": ("layer", "КЛ1 над LightGBM `T3S4.h5.S1`"),
    "KL_LGB5R2": ("layer", "КЛ1 над LightGBM `T3S2.R2`"),
    "D1": ("layer", "слои C4 (D1) над L в B0"),
    "LIN": ("layer", "поправка C7 LIN (блоки M10) над HAR-J"),
    "TREES": ("layer", "деревья LightGBM над опорой, ≤ 400 × 7 листьев"),
}
HH = frozenset({"LGB1", "D1", "HJ", "KL_HJ", "LIN", "XG1"})
HH_B = frozenset({"LGB1", "D1"})
HH_N = frozenset({"HJ", "KL_HJ", "LIN", "LGB1", "XG1"})
HH_D = HH_N                       # ½ ln L + ½ ln LIN: слой D1 снят (те же атомы, что у LIN-only: L входит в канал LIN)
HH_J = frozenset({"HJ", "KL_HJ"})
P5S = frozenset({"HC5", "KL_HC5", "LGB5S4", "KL_LGB5S4"})
P5R2 = frozenset({"HC5", "KL_HC5", "LGB5R2", "KL_LGB5R2"})
M22 = frozenset({"XG22", "LGB22"})
HG_COLS = ["r1", "r5", "r22", "rn1", "rn5", "rn22", "vol22", "vol250", "neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]
GROUPS = {"G4": ["r1", "r5", "r22", "rn1", "rn5", "rn22"], "G5": ["vol22", "vol250"], "G2": ["neg_sh", "morn_sh", "even_sh", "bv_rv", "rskew"]}
LEAVES_BOUND = 400 * 7


def _v(role, slot, text, atoms, **kw) -> dict:
    return dict(role=role, slot=slot, text=text, atoms=frozenset(atoms), **kw)


def _h1() -> dict:
    out = {"BASE": _v("base", "-", "HGT: ln HH½ + деревья(13 признаков HG + ℓ5), ℓ5 = ln P5½ − ln HH½", HH | P5R2 | {"TREES"}, anchor="hh", drop=(), ell5=True, trees=True),
           "T0": _v("off", "деревья", "деревья выключены: F = HH½", HH, anchor="hh", drop=tuple(HG_COLS), ell5=False, trees=False),
           "L0": _v("off", "ℓ5", "вход ℓ5 выключен: деревья над HH½ на 13 признаках (HG)", HH | {"TREES"}, anchor="hh", drop=(), ell5=False, trees=True)}
    for g, cols in GROUPS.items():
        out[g] = _v("off", "группа " + g, f"группа {g} выключена ({', '.join(cols)}); деревья на остальных входах + ℓ5", HH | P5R2 | {"TREES"}, anchor="hh", drop=tuple(cols), ell5=True, trees=True)
    for c in HG_COLS:
        out["F_" + c] = _v("diag", "признак", f"leave-one-out: без признака {c}", HH | P5R2 | {"TREES"}, anchor="hh", drop=(c,), ell5=True, trees=True)
    anc = {"A_B": ("B", HH_B, "опора HH½ → B0 (D1 над L): LIN выключен; ℓ5 относительно новой опоры"),
           "A_N": ("N", HH_N, "опора HH½ → LIN: B0 (D1 над L) выключен; ℓ5 относительно новой опоры"),
           "A_L": ("L", HH_D, "опора HH½ → ½ ln L + ½ ln LIN: слои D1 сняты; ℓ5 относительно новой опоры"),
           "A_J": ("J", HH_J, "опора HH½ → HAR-J FINAL + КЛ1: B0 и LIN выключены; ℓ5 относительно новой опоры")}
    for k, (a, at, t) in anc.items():
        out[k] = _v("off", "опора HH½", t, at | P5R2 | {"TREES"}, anchor=a, drop=(), ell5=True, trees=True)
    out["JOINT"] = _v("joint", "признаки", "совместное исключение признаков, прошедших правило отдельно (состав — по результатам F_*, правило карточки разд. 4)", HH | P5R2 | {"TREES"}, anchor="hh", drop=None, ell5=True, trees=True)
    return out


def _h5() -> dict:
    kw = dict(kind="h5")
    return {"BASE": _v("base", "-", "F5s = ⅔ (½ ln F⁰ + ½ ln L[S4.S1]) + ⅓ ln HH½(d)", HH | P5S, **kw),
            "X_HH": _v("off", "HH½", "канал HH½ выключен: F = P5½s = ½ ln F⁰ + ½ ln L", P5S, **kw),
            "X_F0": _v("off", "F⁰", "F⁰ выключен: ⅔ ln L + ⅓ ln HH½", HH | {"LGB5S4", "KL_LGB5S4"}, **kw),
            "X_L": _v("off", "L", "L выключен: ⅔ ln F⁰ + ⅓ ln HH½", HH | {"HC5", "KL_HC5"}, **kw),
            "KL_F0": _v("off", "КЛ F⁰", "КЛ1 снята с F⁰ (HAR-C без калибровки)", HH | (P5S - {"KL_HC5"}), **kw),
            "KL_L": _v("off", "КЛ L", "КЛ1 снята с L (LightGBM `T3S4.h5.S1` без калибровки)", HH | (P5S - {"KL_LGB5S4"}), **kw),
            "HH_B": _v("off", "опора HH½", "HH½ → B0 (D1 над L): LIN выключен", HH_B | P5S, **kw),
            "HH_N": _v("off", "опора HH½", "HH½ → LIN: B0 выключен", HH_N | P5S, **kw),
            "HH_D": _v("off", "опора HH½", "HH½ → ½ ln L + ½ ln LIN: слои D1 сняты", HH_D | P5S, **kw),
            "HH_J": _v("off", "опора HH½", "HH½ → HAR-J FINAL + КЛ1: B0 и LIN выключены", HH_J | P5S, **kw)}


def _h22() -> dict:
    kw = dict(kind="h22")
    return {"BASE": _v("base", "-", "HS22ss = ⅔ (½ ln X[Kc] + ½ ln L[F3]) + ⅓ ln P5½s(d)", M22 | P5S, **kw),
            "X_P5": _v("off", "P5½s", "канал P5½s выключен: F = M22 = ½ ln X + ½ ln L", M22, **kw),
            "X_X": _v("off", "X", "X выключен: ⅔ ln L22 + ⅓ ln P5½s", {"LGB22"} | P5S, **kw),
            "X_L": _v("off", "L22", "L22 выключен: ⅔ ln X + ⅓ ln P5½s", {"XG22"} | P5S, **kw),
            "P_F0": _v("off", "P5½s", "P5½s → F⁰ (L[S4.S1] выключен в канале)", M22 | {"HC5", "KL_HC5"}, **kw),
            "P_L": _v("off", "P5½s", "P5½s → L[S4.S1] (F⁰ выключен в канале)", M22 | {"LGB5S4", "KL_LGB5S4"}, **kw),
            "KL_F0": _v("off", "КЛ F⁰", "КЛ1 снята с F⁰ в P5½s", M22 | (P5S - {"KL_HC5"}), **kw),
            "KL_L": _v("off", "КЛ L", "КЛ1 снята с L[S4.S1] в P5½s", M22 | (P5S - {"KL_LGB5S4"}), **kw)}


VARIANTS = {1: _h1(), 5: _h5(), 22: _h22()}


def ids(h: int) -> list:
    return list(VARIANTS[h])


def pid(h: int, i: str, full: bool = False) -> str:
    return PREFIX[h] + i + (".full" if full else "")


def registered(h: int, scope: str = "dev") -> list:
    return [pid(h, i, scope == "full") for i in VARIANTS[h]]


def all_registered(scope: str = "dev") -> list:
    return [(i, h) for h in HS for i in registered(h, scope)]


def complexity(h: int, i: str, n_dropped: int = 0) -> dict:
    """Сложность варианта: состав атомов и входы деревьев (h1)."""
    v = VARIANTS[h][i]
    kinds = [ATOMS[a][0] for a in v["atoms"]]
    d = dict(n_atoms=len(v["atoms"]), n_leaf=kinds.count("leaf"), n_layer=kinds.count("layer"), trees_leaves=LEAVES_BOUND if "TREES" in v["atoms"] else 0)
    if h == 1:
        nd = len(v["drop"]) if v["drop"] is not None else n_dropped
        d["n_inputs"] = (len(HG_COLS) - nd + (1 if v["ell5"] else 0)) if v["trees"] else 0
    return d


def role_of(h: int, i: str) -> str:
    return VARIANTS[h][i]["role"]


def note_of(h: int, i: str, full: bool = False) -> str:
    v = VARIANTS[h][i]
    return (f"абляция гибрида R11 (лист Р8-ABL), h{h}, {'full 2017–2025' if full else 'dev'}, роль {v['role']}, слот {v['slot']}; {v['text']}; атомов {len(v['atoms'])}; "
            "решение по (42) и устойчивости, не выбор модели; исследовательская, после просмотра dev R11")


def n_comparisons() -> int:
    """N цикла: пары dev (без BASE), full не в N dev ((178), (215))."""
    return sum(1 for h in HS for i in VARIANTS[h] if i != "BASE")
