"""Т-009, Л70: вспомогательные разделы CEL_KRUG38.md — перечень id → имя, блоки по семействам (форматы и строки точек — как в круге 34, `cel_doc34b`: блоки ``` шириной ≤ 60 знаков, точка и рядом та же точка без
дивидендов, разность доли прибыльных дней и отношения Шарпа, доходности, экспозиции и волатильности к S4w (`cel_grid38.base_of`) и к S4x), медианы по семействам, тексты правил. Всё считается из реестра,
`cel/vol_krug38.json` и сохранённых рядов; руками ничего не печатается."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc34b as B34  # noqa: E402
import cel_grid38 as G38  # noqa: E402

block, med, year_blocks, legend, blocks_of, point_rows = B34.block, B34.med, B34.year_blocks, B34.legend, B34.blocks_of, B34.point_rows
S4W, S4X, BASE_IDS = B34.S4W, B34.S4X, B34.BASE_IDS

def legend(ids,names):
    """Exact long names in Markdown prose, outside width-limited tables."""
    return '\n'.join(f'- **{ids[n]}**: `{n}`' for n in names)
RULES38 = [
    "- wpa(W,P): W=126,252,504 всех сессий; P=45,50,55,60 процентов, минимум20 длинных сессий с определённой доходностью. Только сессии строго до пересмотра. a63 и доля≥P; место не заменяется.",
    "- W252/P50: канонический старый wpa252, контроль, не новая строка и не новая попытка. Граф порогов45↔50↔55↔60; старый K37 не меняется. Если контроль выигрывает G8B, нового кандидата нет.",
    "- Базовые сигналы, дивиденды после налога, ранг ch126a63, веса S50, исполнение, цели и метрики остаются прежними. GA/GC не входят в круг38.",
]


def make_ids():
    ids = {}
    for fam in G38.FAMILY_RU38:
        for i, n in enumerate(G38.family_nodes(fam), 1):
            ids[n] = f"{fam}{i:02d}"
    return {**ids, **BASE_IDS}


def family_blocks(by, ids, stats, fam):
    """Блоки семейства; в конце строки S4x и S4w для сравнения."""
    nodes = G38.family_nodes(fam) + [S4X, S4W]
    out = [legend(ids, nodes), ""]
    for b in blocks_of(by, ids, stats, nodes):
        out += [b, ""]
    return out[:-1]


def summary(by, stats):
    """Медианы по семействам против S4w: точек, экс/осн, вол/осн, ΔШарп, Δдох. (кал.), Δприб, число точек с Шарпом не ниже S4w; последняя строка — все точки круга."""
    rows = []
    for fam, names in [(f, G38.family_nodes(f)) for f in G38.FAMILY_RU38] + [("S4", [n for f in G38.FAMILY_RU38 for n in G38.family_nodes(f)])]:
        x = []
        for n in names:
            if n in by.index and n in stats and S4W in stats:
                a, r0 = by.loc[n], by.loc[S4W]
                x.append((a["expo"] / r0["expo"], stats[n]["vol"] / stats[S4W]["vol"], a["sharpe"] - r0["sharpe"], a["ret_k"] - r0["ret_k"], a["wr_t"] - r0["wr_t"]))
        if x:
            c = list(zip(*x))
            rows.append([fam, len(x), f"{med(c[0]):.2f}", f"{med(c[1]):.2f}", f"{med(c[2]):+.3f}", f"{med(c[3]):+.1f}", f"{med(c[4]):+.1f}", sum(v >= 0 for v in c[2])])
    return block(["сем.", "точек", "экс/R", "вол/R", "ΔШарп", "Δдох.", "Δприб", "Ш≥R"], rows)


if __name__ == "__main__":
    ids = make_ids()
    assert ids[S4W] == "S4w" and ids[S4X] == "S4x" and len(set(ids.values())) == len(ids) == 14 and ids[G38.family_nodes("G8A")[0]] == "G8A01"
    assert S4X in legend(ids, [S4X])
    print("OK")

