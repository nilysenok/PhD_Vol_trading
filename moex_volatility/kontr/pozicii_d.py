"""Позиции подхода D (бинарный затвор по масштабу волатильности) для S1, S2 кодом `approach_d_v4`."""
import pandas as pd

from . import pozicii_a
from .pozicii_c import COLS, stroki, vybor_gorizonta


def pozicii_d(ctx):
    """D для S1, S2: (кадр позиций, выбранные горизонты). Затвор: позиция A остаётся или обнуляется."""
    _, v4 = pozicii_a.zagruzit_kod()
    rows, vybor = [], []
    for sid, sname in pozicii_a.STRATEGII:
        res, params, _ = v4.approach_d_v4(sid, "daily", ctx["dates"], ctx["A"][sid][0], ctx["sigma"], False,
                                          ctx["lr"], ctx["n"])
        rows += stroki(res, ctx, sname)
        vybor += vybor_gorizonta(params, ctx, v4.STRATEGY_NAMES[sid], "D")
    return pd.DataFrame(rows, columns=COLS), pd.DataFrame(vybor)
