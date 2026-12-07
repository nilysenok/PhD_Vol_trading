"""Т-008, Л38: генерация CEL_KRUG12.md из реестра (круги 1–12), `cel/vol_krug12.json`, текста `cel/vyvody_krug12.md` и сохранённых рядов. Кандидаты — по карточке («Круг 12», «К воротам», названо до счёта):
(1) главный — лучшая по K_k допущенная точка S4 круга 12; (2) по одной на семейства FA…FE; S3 закреплена. Порядок: меньшее K_k, затем проще, затем меньший номер. Ряд кандидата на разработке побитно равен ряду
уже открытой точки или уже названного кандидата — берётся следующая по K_k (в семействе; для главного — в круге); отпавшие названы в документе. K_k узла — среднее `mera_k` узла и его соседей по решётке круга 12
(у узла, который уже был в реестре кругов 1–11, — по решётке круга 12, а не прежней). Таблицы — в блоках ``` шириной ≤ 60 знаков: длинные имена вынесены в перечень «id → имя»."""
from __future__ import annotations

import functools
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_doc as DOC  # noqa: E402
import cel_doc10b as D10B  # noqa: E402
import cel_doc12b as B12  # noqa: E402
import cel_grid12 as G12  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run12 as R12  # noqa: E402
import cel_vorota as V  # noqa: E402

DOC12 = R.CEL.parent / "CEL_KRUG12.md"
FAMS = list(G12.FAMILY_RU12)
MAIN = "главный (круг 12)"
OTKR = "otkr_razrabotka"


def load_stats():
    return json.loads(R12.VOL12.read_text(encoding="utf-8")) if R12.VOL12.exists() else {}


def own_names(df):
    """Точки круга 12 (строки реестра) и точка сравнения: их ряды — `cel/<имя>/`."""
    return set(df.loc[df["krug"] == 12, "name"]) | {G12.REF12}


def series_path(name, own, root=R.CEL):
    """Сохранённый ряд разработки: своя точка (`own_names`) и любая уже сохранённая — `cel/<имя>/`; остальные открытые точки (в том числе двойники `exd` без строки реестра и точки круга 9 с
    рядом, не совпадающим с реестром до поправки единиц VTBR) — `cel/otkr_razrabotka/<имя>/` (счёт нынешним кодом)."""
    p = root / name / "daily.parquet"
    return p if name in own or p.exists() else root / OTKR / name / "daily.parquet"


@functools.lru_cache(maxsize=None)
def _fingerprint(path, mtime):
    q = pd.read_parquet(path)
    return hashlib.sha256(pd.util.hash_pandas_object(q, index=False).values.tobytes() + str(list(q.columns)).encode()).hexdigest()


def fingerprint(path):
    """Отпечаток сохранённого ряда (все столбцы файла: дата, бумага, позиция, доходности обоих исполнений, комиссия, входы, масштаб): равенство отпечатков — побитное равенство рядов."""
    return _fingerprint(str(path), Path(path).stat().st_mtime_ns)


def node_rows(df):
    """Строки узлов семейств круга 12 с K_k по решётке круга 12: DataFrame (name, fam, kk, cx, num, admitted)."""
    by, allp, out = df.set_index("name", drop=False), G12.all_by_name12(), []
    for fam in FAMS:
        for n in G12.family_nodes(fam):
            r = by.loc[n]
            kk = float(np.mean([r["mera_k"]] + [by.loc[x, "mera_k"] for x in G12.neighbours_names(n)]))
            out.append({"name": n, "fam": fam, "kk": round(kk, 9), "K_k": kk, "cx": allp[n].complexity(), "num": int(r["num"]), "admitted": bool(r["admitted"])})
    return pd.DataFrame(out)


def ranked(df):
    d = node_rows(df)
    return d[d["admitted"]].sort_values(["kk", "cx", "num"])


def select12(df, opened_s4, root=R.CEL, ensure=None):
    """({роль: S4}, [(отпавшая точка, роль, с чем совпал ряд)]): главный и по одному на семейство; ряд, побитно равный ряду открытой точки или названного кандидата, отпадает.
    ensure(имя) — досчитать и сохранить ряд, если его нет (только при счёте круга)."""
    names, fp = own_names(df), {}

    def fprint(n):
        p = series_path(n, names, root)
        if not p.exists() and ensure is not None:
            ensure(n)
        return fp.setdefault(n, fingerprint(p))

    named, dropped, r = {}, [], ranked(df)

    def pick(role, cand):
        for n in cand["name"]:
            same = next((x for x in list(opened_s4) + list(named.values()) if x == n or fprint(x) == fprint(n)), None)
            if same is None:
                named[role] = n
                return
            dropped.append((n, role, same))

    pick(MAIN, r)
    for fam in FAMS:
        pick(f"семейство {fam}", r[r["fam"] == fam])
    return named, dropped


def head_text(df, nodes):
    d = df[df["krug"] == 12]
    div = d[d["fam"].isin(FAMS)]
    per = ", ".join(f + " " + str(int((div["fam"] == f).sum())) for f in FAMS)
    return (f"Разработка: бары ≤ 30.12.2021; оценка 05.01.2015 … 30.12.2021; половины 2015–2018 и 2019–2021. Строк круга 12 в реестре — {len(d)} (номера {int(d['num'].min())}–{int(d['num'].max())}): "
            f"точек с `dv` {len(div)} ({per}), основ без дивидендов {len(d) - len(div)}; допущено {int(div['admitted'].sum())}. Сочетаний по перечню {len(nodes)} (карточка: 65); из них в реестре "
            f"кругов 1–11 уже были {len(nodes) - len(div)}. Ворота НЕ открывались. Все числа — разработка: подбор и счёт идут на одних данных, это потолок, честной половины нет (половины приведены "
            "справочно). Шарп — избыточный, ставка — фактическая ключевая, √252; доходность и сделки — календарная шкала («в год» = сумма / 7 лет); мера и K — `mera_k`, `K_k`; цели напечатаны без "
            "дивидендов, у точек с `dv` рядом — те же точки без них.")


def cand_text(named, dropped, ids):
    out = ["Роли: " + "; ".join(f"{role} — {ids[n]}" for role, n in named.items()) + ".", ""]
    out += [f"- Отпала {ids.get(n, n)} ({role}): " + ("точка уже названа выше (главный или другое семейство)" if x == n and n in named.values() else "точка уже открыта" if x == n
                                                      else f"ряд на разработке побитно равен ряду точки {ids.get(x, x)}") + "; взята следующая по K_k." for n, role, x in dropped]
    return out + ([""] if dropped else [])


def render(df, vyvody, root=R.CEL, opened=()):
    by, stats = df.set_index("name", drop=False), load_stats()
    nodes = [n for f in FAMS for n in G12.family_nodes(f)]
    nr = node_rows(df).set_index("name")
    by.loc[nr.index, "K_k"] = nr["K_k"]                                                # K_k узлов — по решётке круга 12
    ids, names = B12.make_ids(by), own_names(df)
    open_s4 = [p[1] for p in opened]
    named, dropped = select12(df, open_s4, root)
    path_of = lambda n: series_path(n, names, root)                                      # noqa: E731
    cands = list(named.values())
    out = ["# CEL_KRUG12 — круг 12, разработка 2015–2021 (Т-008; генерируется `scripts/trend/cel.py`, не править руками)", "", head_text(df, nodes), "",
           "## Кандидаты круга (только по разработке; S3 закреплена; R — точка сравнения)", "", B12.B11.legend(ids, [G12.S3_FIXED, G12.REF12] + cands), ""]
    out += ["Шесть показателей, отставания, половины, next, допуск, экспозиция, веса и волатильность (`R` — точка сравнения):", ""]
    for b in B12.blocks4(by, ids, stats, [G12.S3_FIXED, G12.REF12] + cands):
        out += [b, ""]
    out += notes_lines(named, dropped, ids, df)
    out += ["", "Уже открытые пары (%d): " % len(opened) + ("; ".join(f"{i}: {a} + {b}" for i, (a, b) in enumerate(opened, 1)) if opened else "—") + ".", ""]
    out += ["## Экспозиция и волатильность: что подняло и чем заплачено (медианы по семействам против R)", "", B12.summary(by, stats), ""]
    for fam in FAMS:
        out += [f"## Семейство {fam}. {G12.FAMILY_RU12[fam]} ({len(G12.family_nodes(fam))} узлов)", ""] + B12.family_blocks(by, ids, stats, fam) + [""]
    out += ["## Шарп и экспозиция по годам названных точек и R (по сохранённым рядам)", "", *B12.year_blocks(by, ids, [G12.REF12] + cands, root, path_of), ""]
    out += ["## Правила и данные круга 12", "", *B12.RULES12, "", "## Выводы", "", vyvody.strip() if vyvody else "(текст — `cel/vyvody_krug12.md`, ещё не написан)", ""]
    return "\n".join(out)


def notes_lines(named, dropped, ids, df):
    out = cand_text(named, dropped, ids)
    d = df[(df["krug"] == 12) & df["fam"].isin(FAMS)]
    for fam in FAMS:
        x = d[d["fam"] == fam].sort_values(["K_k", "num"])
        if len(x) and not x.iloc[0]["admitted"]:
            r = x.iloc[0]
            out.append(f"- {fam}: лучшая по K_k точка {ids.get(r['name'], r['name'])} ({DOC.pct(r['K_k'])} %) не допущена: {D10B.reason(r)}.")
    return out


def build(df, root=R.CEL, opened=None):
    p = root / "vyvody_krug12.md"
    op = V.opened_pairs(12) if opened is None else opened
    return render(df, p.read_text(encoding="utf-8") if p.exists() else "", root, op)
