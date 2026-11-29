"""Р5-C7R, K7-11: подача входов контролей и абляций цикла 7 и контроль к2 (карточки C7 разд. 5; ARH7 6.3; рецепты — `ladder.recipe`).

- LINk (`shift = "x"`): все блоки x и r сдвинуты на 252 сессии бумаги без переноса (`feat_h1.shift_block`, первые 252 → NaN → 0 в стандартизации); ℓ и ядро не сдвигаются.
- GBMp (`shift = "tree"`): деревьям подаются строки со сдвинутыми ℓ и x на 252, LIN-часть — прежние строки (контроль той же ёмкости, класс № 190).
- к2 (`C2k`): 19 перестановок блоков x вместе (все столбцы одним индексом, блоки по 22 сессии бумаги; h22 — по 66), seed 1…19, без `np.roll`; ℓ и ядро не трогаются.
  p = (1 + #{М17_перест ≤ М17_F}) / 20, то же по D1 рядом.
- абляция `F.abl_<блок>` (k3): тот же вид, что принят, без блока x (или без ℓ: w ≡ 0, ℓ не подаётся и деревьям). Диагностика, на выбор не влияет.
`prepare` -> (Rows для LIN-части, `tree` для GBMp или None, `walk.Variant`)."""
from __future__ import annotations

from models_v2.gl3v.t4c7 import feat_h1 as FE, ladder as LD, walk as W
from models_v2.gl3v.t4c7.lin import Rows

SHIFT, N_PERM = LD.SHIFT, 19


def with_x(rows: Rows, X, ell=None) -> Rows:
    return Rows(rows.tk, rows.ell if ell is None else ell, X, rows.base_ln, rows.y, rows.d, rows.tp)


def shifted(rows: Rows, with_ell: bool = False) -> Rows:
    """Строки со значениями той же бумаги на 252 сессии раньше (первые 252 — NaN, без переноса); ℓ — только при `with_ell` (деревья GBMp)."""
    ell = FE.shift_block(rows.ell[:, None], rows.tk, SHIFT)[:, 0] if with_ell else None
    return with_x(rows, FE.shift_block(rows.X, rows.tk, SHIFT), ell)


def permuted(rows: Rows, seed: int, blk: int) -> Rows:
    return with_x(rows, FE.perm_block(rows.X, rows.tk, seed, blk))


def abl_recipe(rec: dict, drop: str) -> dict:
    """Рецепт принятого вида без блока `drop` («ℓ» — без разрыва ML–ядро)."""
    if drop == "ℓ":
        return dict(rec, use_ell=False, tree_ell=False)
    return dict(rec, blocks=tuple(b for b in rec["blocks"] if b != drop))


def prepare(rows: Rows, h: int, name: str, rec: dict, seed: int | None = None) -> tuple:
    """Строки, подача деревьев и `Variant` по рецепту (`ladder.recipe`); столбцы X — блоки рецепта в порядке кадра."""
    keep = LD.cols(h, rec["blocks"])
    R = with_x(rows, rows.X[:, keep])
    tree, ue = None, rec.get("use_ell", True)
    if rec.get("shift") == "x":
        R = shifted(R)
    elif rec.get("shift") == "tree":
        tree = shifted(R, True)
    elif rec["kind"] == "perm":
        R = permuted(R, seed, rec["block_len"])
    drop = set(LD.cols(h, rec.get("tree_drop", ())))
    tcols = tuple(j for j, g in enumerate(keep) if g not in drop) if drop else None
    return R, tree, W.Variant(name, rec["kind"] if rec["kind"] != "perm" else rec["inner"], ue, tcols, rec.get("tree_ell", ue))


def c2k(score_of_seed, f_score: dict, n: int = N_PERM) -> dict:
    """`score_of_seed(seed)` -> {m17, d1} прогона принятого вида на переставленных блоках; p по М17 (решение) и по D1 (рядом)."""
    s = [score_of_seed(sd) for sd in range(1, n + 1)]
    m, d = [x["m17"] for x in s], [x["d1"] for x in s]
    n_m, n_d = int(sum(x <= f_score["m17"] for x in m)), int(sum(x <= f_score["d1"] for x in d))
    return dict(m17_perm=m, d1_perm=d, n_le=n_m, n_le_d1=n_d, p=(1 + n_m) / (n + 1), p_d1=(1 + n_d) / (n + 1))


def perm_recipe(h: int, rec: dict) -> dict:
    """Рецепт к2 для принятого вида `rec`: `ladder.recipe(h, "C2k")` с видом принятой ступени (`inner`) и её блоками."""
    return dict(LD.recipe(h, "C2k"), inner=rec["kind"], blocks=rec["blocks"], use_ell=rec.get("use_ell", True))
