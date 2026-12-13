"""Т-007, Л34: генерация CEL_KRUG11.md из реестра (круги 1–11), `cel/vol_krug11.json`, текста `cel/vyvody_krug11.md` и сохранённых рядов названных точек. Таблицы — в блоках ``` шириной не более 60 знаков
(`block`): длинные имена вынесены в перечень «id → имя», в таблицах стоят id (`EA01`; `EA01б` — та же точка без дивидендов). Кандидаты — по карточке («Т-007 … круг 11», «К воротам», названо до счёта): (1) главный —
лучшая по K_k допущенная точка S4 круга 11; (2) по одной на семейства EA…EE (совпавшая с главной — следующая в семействе); S3 закреплена. Порядок: меньшее K_k, затем проще, затем меньший номер.
Ворота не открывались; открытые пары (47 строк `cel/vorota.csv` на момент названия) пропускаются."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc11b as B11  # noqa: E402
import cel_grid11 as G11  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run11 as R11  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC11 = R.CEL.parent / "CEL_KRUG11.md"
FAMS = list(G11.FAMILY_RU11)
MAIN = "главный (круг 11)"


def ranked(df):
    """Допущенные точки S4 круга 11 с `dv` (новые), по K_k, проще, меньший номер."""
    d = df[(df["krug"] == 11) & df["fam"].isin(FAMS) & df["admitted"]]
    allp = G11.all_by_name11()
    return d.assign(kk=d["K_k"].round(9), cx=[allp[n].complexity() for n in d["name"]]).sort_values(["kk", "cx", "num"])


def select11(df, opened=()):
    """({роль: S4}, {семейство: пояснение}): главный и по одному на семейство (совпавший с главным — следующий в семействе); открытые пары (с закреплённой S3) пропускаются."""
    op = {p[1] for p in opened if p[0] == G11.S3_FIXED}
    r = ranked(df)
    r = r[~r["name"].isin(op)]
    out, notes = {}, {}
    if len(r):
        out[MAIN] = r.iloc[0]["name"]
    for fam in FAMS:
        d = r[(r["fam"] == fam) & (r["name"] != out.get(MAIN))]
        if len(d):
            out[f"семейство {fam}"] = d.iloc[0]["name"]
        else:
            notes[fam] = "допущенных точек нет (или единственная совпала с главной)"
    return out, notes


def load_vol():
    return json.loads(R11.VOL11.read_text(encoding="utf-8")) if R11.VOL11.exists() else {}


def head_text(df):
    d = df[df["krug"] == 11]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    nodes = sum(len(G11.family_nodes(f)) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 11 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. "
            f"Сочетаний по перечню {nodes} (карточка: 108); из них в реестре кругов 1–10 уже были {nodes - len(div)}. "
            "Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены справочно). Шарп — избыточный, ставка — "
            "фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без дивидендов, у точек с `dv` рядом — те же точки без них.")


def render(df, vyvody, root=R.CEL, opened=()):
    by, vol = df.set_index("name", drop=False), load_vol()
    nm, notes = select11(df, opened)
    ids = B11.make_ids(by)
    out = ["# CEL_KRUG11 — круг 11, разработка 2015–2021 (Т-007; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df), "",
           "## Кандидаты круга (только по разработке; S3 закреплена)", "", B11.legend(ids, [G11.S3_FIXED] + list(nm.values())), ""]
    out += B11.cand_blocks(by, ids, vol, G11.S3_FIXED, nm)
    out += [f"- Семейство {f}: пары нет — {why}." for f, why in notes.items()]
    out += B11.not_admitted(by, ids, df)
    out +=["", "Уже открытые пары (47): " + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Волатильность портфеля: что снизило и чем заплачено (медианы по семействам против основы)", "", *B11.vol_summary(by, vol), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G11.FAMILY_RU11[fam]} ({len(G11.family_nodes(fam))} узлов)", ""] + B11.family_blocks(by, ids, vol, fam) + [""]
    out += ["## Шарп по годам названных точек (по сохранённым рядам)", "", *B11.year_blocks(by, ids, list(nm.values()), root), ""]
    out += ["## Правила и данные круга 11", "", *B11.RULES11, ""]
    out += ["## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug11.md`, ещё не написан)", ""]
    return "\n".join(out)


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug11.md"
    op = V.opened_pairs(11) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)


