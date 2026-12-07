"""FORMY.csv / FORMY.md (≤ 60 знаков) и траектория веса. Формы `D`, `P`, `P+S`, `D+S`; плюс — лучше действующей (QLIKE ниже). Выбор формы лист не делает (Л-034)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nhs import forms, spec

ORDER = ("D", "P", "D+S", "P+S")
NAMES = {"D": "D", "P": "P", "DS": "D+S", "PS": "P+S"}
VER = {"1": "h1", "5": "h5", "22": "h22 б/с", "22k": "h22 с/с"}
KNOWN = {("1", "D"): 0.267819, ("1", "P"): 0.267446, ("5", "D"): 0.361472, ("5", "P"): 0.369732,
         ("22", "D"): 0.434424, ("22", "P"): 0.447892, ("22k", "D"): 0.417082, ("22k", "P"): 0.429803}


def rows_of(key: str, parts: dict) -> tuple:
    """Строки таблицы одной версии и траектория веса."""
    T = {k: forms.table_of(fr) for k, (fr, _) in parts.items()}
    base = T["D"]
    q = {k: score_m(L) for k, L in T.items()}
    tb = {k: forms.per_ticker(L) for k, L in T.items()}
    out, traj = [], []
    for k in ("D", "P", "DS", "PS"):
        fr, ws = parts[k]
        r = {"ver": VER[key], "forma": NAMES[k], "m17": q[k], "pct_D": 100 * (1 - q[k] / q["D"]), "better17": 0 if k == "D" else int((tb[k] < tb["D"]).sum())}
        for y in spec.YEARS:
            r[f"y{y}"] = 100 * (1 - score_m(L_y(T[k], y)) / score_m(L_y(base, y)))
        wy = forms.mean_w_by_year(fr, ws)
        r.update({f"w{y}": wy[y] for y in spec.YEARS})
        out.append(r)
        if ws is not None and key != "22k":  # вес h22 с сигналом тот же, что без сигнала
            f0 = fr[0]
            w = np.mean(ws, axis=0)
            d = pd.DataFrame({"ver": VER[key], "forma": NAMES[k], "date": f0["date"].to_numpy(), "w": w}).groupby(["ver", "forma", "date"], as_index=False)["w"].mean()
            traj.append(d)
    return out, traj


def score_m(L: pd.DataFrame) -> float:
    from models_v2.gl3v.lgbm_h5a import score
    return score.m17_of(L)


def L_y(L: pd.DataFrame, y: int) -> pd.DataFrame:
    return L[L["year"] == y]


def f6(x: float) -> str:
    return "—" if pd.isna(x) else f"{x:.6f}".replace(".", ",")


def f2(x: float, p: int = 1, sign: bool = True) -> str:
    return "—" if pd.isna(x) else (f"{x:+.{p}f}" if sign else f"{x:.{p}f}").replace(".", ",")


def md(df: pd.DataFrame) -> str:
    L = ["# FORMY: слой S на dev 2017–2021 (В27-SLOJ)", "", "М17 dev строгое (цель ≤ 31.12.2021). Плюс — лучше D.", "D — действующая, P — круг 2, S — смесь с HAR-J,",
         "вес PIT по закрытым парам. Форму выбирает дирижёр.", ""]
    for ver in VER.values():
        d = df[df["ver"] == ver].set_index("forma").loc[list(ORDER)]
        L += [f"## {ver}", "", "| форма | М17 dev | к D,% | бумаг |", "|---|---|---|---|"]
        L += [f"| {k} | {f6(r.m17)} | {f2(r.pct_D, 2)} | {'—' if k == 'D' else r.better17} |" for k, r in d.iterrows()]
        L += ["", "по годам, % к D", "", "| форма | 2017 | 2018 | 2019 | 2020 | 2021 |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | " + " | ".join(f2(r[f"y{y}"]) for y in spec.YEARS) + " |" for k, r in d.iterrows() if k in ("P", "D+S", "P+S")]
        L += ["", "средний вес w по годам", "", "| форма | 2017 | 2018 | 2019 | 2020 | 2021 |", "|---|---|---|---|---|---|"]
        L += [f"| {k} | " + " | ".join(f2(r[f"w{y}"], 3, False) for y in spec.YEARS) + " |" for k, r in d.iterrows() if k in ("D+S", "P+S")] + [""]
    return "\n".join(L) + "\n"


def build(ctx=None) -> tuple:
    """Таблица форм всех горизонтов; известный ответ строк D и P — до шести знаков, иначе отказ."""
    rows, traj = [], []
    for h in spec.HORIZONS:
        for key, parts in forms.variants(h, ctx).items():
            r, t = rows_of(key, parts)
            for x in r:
                k = (key, {"D+S": "DS", "P+S": "PS"}.get(x["forma"], x["forma"]))
                if k in KNOWN and abs(x["m17"] - KNOWN[k]) > 6e-7:
                    raise RuntimeError(f"известный ответ {k}: {x['m17']:.6f} ≠ {KNOWN[k]}")
            rows += r
            traj += t
    return pd.DataFrame(rows), pd.concat(traj, ignore_index=True)


def write(ctx=None, doc: Path | None = None, out: Path | None = None) -> int:
    df, tr = build(ctx)
    doc, out = Path(doc or spec.DOC), Path(out or spec.OUT)
    text = md(df)
    wide = [ln for ln in text.splitlines() if ln.startswith("|") and len(ln) > 60]
    if wide:
        raise ValueError(f"строки шире 60 знаков: {wide}")
    doc.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(doc / "FORMY.csv", index=False)
    (doc / "FORMY.md").write_text(text, encoding="utf-8")
    tr.to_csv(out / "TRAEKTORIYA_W.csv", index=False)
    print(text)
    return 0
