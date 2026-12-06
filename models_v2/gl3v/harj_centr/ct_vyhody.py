"""HARJ-CENTR: выходы круга в `docs/plany/harj/CENTR/K<N>/`: `STUPENI.csv`, `VYBOR.md`, `REZULTAT.md`, `GATES.md` (+ `DEV.csv`, `DEV.sha256`, `KONTROL.json`, `OHRANA.json` шагами). Все тексты строятся из `STUPENI.csv` кругов, реестра и файлов круга,
а не из памяти счёта, поэтому `--check` строит их заново и сверяет. Таблицы `.md` — не шире 60 знаков."""
from __future__ import annotations

import io
import json

import pandas as pd

from . import ct_metr as M, ct_reestr as RE, ct_sosedi as N, ct_spec as S, ct_vybor as V, k7_legenda as LG

H = S.HORIZONS
TEXTS = ("VYBOR.md", "REZULTAT.md", "STUPENI.csv")
WIDTH, TOP = 60, 40
f = LG.f


def stupen_row(c: S.Kl, num: dict) -> dict:
    dv, dvb = M.deviations(num["full"], num["test"]), M.deviations(num["full_b"], num["test"])
    d, d_b = max(abs(v) for v in dv.values()), max(abs(v) for v in dvb.values())
    row = {"id": c.id, "forma": c.forma, "lagi": "-".join(map(str, c.lagi)), "okno_mes": c.okno_mes, "k_up": c.k_up, "parametrov_na_bumagu": c.param}
    row.update({f"full_h{h}": round(num["full"][h], 6) for h in H} | {f"test2019_h{h}": round(num["test"][h], 6) for h in H})
    row.update({f"otkl_full_h{h}_%": dv[("F", h)] for h in H} | {f"otkl_test2019_h{h}_%": dv[("T", h)] for h in H})
    row.update({"D_%": d} | {f"full_B_h{h}": round(num["full_b"][h], 6) for h in H} | {"D_B_%": d_b, "planka": M.planka_text(M.planka(d, d_b))})
    for h in H:
        row.update({f"zameny_full_h{h}": num["zam"][h], f"zameny_sverhu_full_h{h}": num["zam_up"][h], f"zameny_test2019_h{h}": num["zam_t"][h], f"zameny_sverhu_test2019_h{h}": num["zam_up_t"][h]})
    row["bez_novoj_informacii_testa"] = bool(all(v == 0 for v in num["new_info"].values()))
    row.update({f"sha_full_h{h}": num["sha_full"][h] for h in H} | {f"sha_test2019_h{h}": num["sha_test"][h] for h in H})
    return row


def stupeni_text(rows: list) -> str:
    return pd.DataFrame(rows).to_csv(index=False)


def rule_text(n: int) -> str:
    """Раздел «Правило выбора» карточки круга (если в карточке круга его нет — карточки круга 12: правило действует на все круги центрирования)."""
    for k in (n, 12):
        p = S.docs(k) / "KARTOCHKA.md"
        if p.exists() and "## Правило выбора" in p.read_text(encoding="utf-8"):
            part = p.read_text(encoding="utf-8").split("## Правило выбора", 1)[1].split("\n## ", 1)[0]
            return "\n".join(("> " + ln if ln.strip() else ">") for ln in part.strip().splitlines())
    S.die("в карточках кругов нет раздела «Правило выбора»")


def _lines(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows]


def table(head: list, rows: list, ic: int | None = None) -> list:
    """Строки таблицы. Столбец `ic` — имя клетки: если хотя бы одна строка шире 60 знаков, в таблице вместо имени номер строки (столбец «№»; если первый столбец уже «#» — имени нет вовсе),
    а под таблицей — список «номер — имя клетки». Когда всё помещается, вывод прежний."""
    L = _lines(head, rows)
    if ic is not None and any(len(x) > WIDTH for x in L):
        nums = [str(i + 1) for i in range(len(rows))]
        if ic == 1 and head[0] == "#":
            h2, r2 = [x for j, x in enumerate(head) if j != ic], [[x for j, x in enumerate(r) if j != ic] for r in rows]
        else:
            h2, r2 = ["№" if j == ic else x for j, x in enumerate(head)], [[nums[i] if j == ic else x for j, x in enumerate(r)] for i, r in enumerate(rows)]
        L = _lines(h2, r2) + [""] + [f"{n} — {r[ic]}" for n, r in zip(nums, rows)]
        tab = L[: len(rows) + 2]
    else:
        tab = L
    assert all(len(x) <= WIDTH for x in tab), "таблица шире 60 знаков"
    return L


def vybor_md(n: int, df: pd.DataFrame, comp: dict, n_cells: int, bad: list) -> str:
    sel, bez = V.for_circle(n, df, comp), n in V.BEZ_VYBORA
    ot, sc = (df[df["krug"].isin(V.OTBOR)] if bez else df), LG.scope(n)
    L = ([LG.first_bez(n, sel), ""] if bez else []) + [f"# Выбор круга {n}" + (" — соседи, не отбор (выбор не применяется)" if bez else " (правило карточки, применено буквально)"), "",
         "Правило («Правило выбора» карточки; действует на все круги центрирования):", "", rule_text(n), ""] + ([LG.rule_note(n), ""] if bez else []) + ["## Применение", "",
         f"1. Допустимых клеток {len(df[df['krug'] == n]) if len(df) else 0} из {n_cells} в круге {n}; " + (f"в кругах отбора {V.OTBOR[0]}–{V.OTBOR[-1]}: {len(ot)}; " if bez else "") + f"всего в кругах 12–{n}: {len(df)}." + (f" Не допущены: {', '.join(bad)}." if bad else ""),
         f"2. Планка 0 (D ≤ 2 % и D_Б ≤ 2 %) среди {sc}: {sel['planka0']} клеток; без неё кандидатом не становится."]
    if sel["kand"] is None:
        return "\n".join(L + ["3. Кандидата нет: ни одна допустимая клетка не взяла планку 0. K11.Jl15 остаётся базовой.", ""]) + "\n"
    k = sel["kand"]
    L += [f"3. Наименьшая D среди {sc}: {f(sel['dmin'], 3)} %. Группа (D больше наименьшей менее чем на 0,10 п.п., включая наименьшую): {len(sel['group'])}.", "",
          "Столбцы «±2, %» и «±3, %» — доля посчитанных соседей, %, у которых все шесть чисел в ±2 % и в ±3 %; «посчитано» — k из n соседей клетки.", ""]
    shares = [(r, N.summary(N.rows_of(N.key_of_row(r), comp))) for r in sel["group"][:TOP]]
    L += table(["id", "D, %", "±2, %", "±3, %", "лагов", "посчитано"], [[r["id"], f(r["D_%"]), f(100 * s["dolya2"], 0), f(100 * s["dolya3"], 0), str(len(N.key_of_row(r)[1])), f"{s['poschitano']} из {s['vsego']}"] for r, s in shares], 0)
    t = LG.tie_note(sel, comp)
    sm = N.summary(N.rows_of(N.key_of_row(k), comp))
    L += ([""] + t if t else []) + ["", f"4. Кандидат{' по правилу' if bez else ''}: **{k['id']}**{LG.base_note(k)} — D = {LG.fd(k['D_%'], 3)} %, D_Б = {LG.fd(k['D_B_%'], 3)} %, планка {k['planka']}; K11.Jl15 остаётся базовой до решения владельца."]
    L += [f"5. Соседей {sm['vsego']}, посчитано {sm['poschitano']}; в ±2 %: {sm['v2']} ({f(100 * sm['dolya2'], 1)} %); в ±3 %: {sm['v3']} ({f(100 * sm['dolya3'], 1)} %).",
          f"6. Остановка (планка 2 и все соседи посчитаны): {'да' if V.stop(sel, comp) else 'нет'}" + ("" if not sm["ne_poschitano"] else "; не посчитаны: " + ", ".join(f"{r['os']} {N.spec_of(r['key'])}" for r in sm["ne_poschitano"])) + "."]
    ref = LG.reference(n, df, comp, sel) if bez else None
    L += ([f"7. {ref}"] if ref else []) + ["", "## Вторая картина (справочно, кандидатом не считается)" + (f"; по клеткам {sc}" if bez else ""), ""]
    L += table(["h", "клетка с наименьшей D_h", "D_h, %"], [[str(h), r["id"], f(d)] for h, (r, d) in V.second_picture(ot).items()], 1)
    return "\n".join(L) + "\n"


def rezultat_md(n: int, df: pd.DataFrame, comp: dict, schet: dict) -> str:
    sel, cur, bez = V.for_circle(n, df, comp), df[df["krug"] == n].sort_values("D_%", kind="stable"), n in V.BEZ_VYBORA
    pl, k = cur["planka"].astype(str), sel["kand"]
    stats = f"в круге {n}: клеток {len(cur)}, планка 0 — {int((pl != 'нет').sum())}, планка 1 — {int(pl.isin(['1', '2']).sum())}, планка 2 — {int((pl == '2').sum())}; K11.Jl15 остаётся базовой."
    dd = f"{k['id']}{LG.base_note(k)}, D = {LG.fd(k['D_%'])} %, D_Б = {LG.fd(k['D_B_%'])} %, планка {k['planka']}" if k else ""
    top = cur.head(TOP)
    line = f"Кандидат{' по правилу' if bez else ''}: {dd}; {stats}" if k else f"Кандидата нет: ни одна клетка не взяла планку 0; {stats}"
    ref = LG.reference(n, df, comp, sel) if bez else None
    head = [LG.first_bez(n, sel), "", line] + (["", ref] if ref else []) if bez else [line]
    L = head +["", f"# Круг {n}" + (" — соседи, не отбор" if bez else "") + ": шесть чисел, отклонения от целей, мера близости", "", "Цели: full 0,480; 0,740; 0,900 · тест 2019 (отдельный прогон) 0,297; 0,413; 0,456. Чтение А (каноническое): среднее по 17 бумагам, год даты прогноза 2017–2025. D — наибольшее по модулю из шести отклонений; D_Б — то же с тремя full в чтении Б. Не больше 40 лучших клеток по D; полная таблица — `STUPENI.csv`.", ""]
    L += LG.legend(k["id"] if k else (cur.iloc[0]["id"] if len(cur) else None)) + ["## По D", ""]
    L += table(["#", "id", "D, %", "D_Б, %", "пл."], [[str(i + 1), r["id"], f(r["D_%"]), f(r["D_B_%"]), str(r["planka"])] for i, r in enumerate(top.to_dict("records"))], 1)
    for name, cols in (("full", [f"otkl_full_h{h}_%" for h in H]), ("тест 2019", [f"otkl_test2019_h{h}_%" for h in H])):
        L += ["", f"## Отклонения {name}, %", ""] + table(["id"] + [f"{'F' if name == 'full' else 'T'}{h}" for h in H], [[r["id"]] + [f(r[c]) for c in cols] for r in top.to_dict("records")], 0)
    kr = schet["krugi"].get(str(n), {})
    L += ["", "## Счётчики", "", f"- просмотров full в круге: {kr.get('full_v_kruge')}; нарастающим итогом: {kr.get('full_nakopl')} (начало {schet['nachalo']['full']})",
          f"- актов теста 2019 в круге: {kr.get('t2019_v_kruge')}; нарастающим итогом: {kr.get('t2019_nakopl')} (начало {schet['nachalo']['t2019']}); уникальных пар: {kr.get('t2019_unikalnyh_par_nakopl')}",
          f"- из актов теста без новой информации: в круге {kr.get('t2019_bez_novoj_informacii_v_kruge')}, нарастающим итогом {kr.get('t2019_bez_novoj_informacii_nakopl')}", "", "Подробности: `STUPENI.csv`, `VYBOR.md`, `GATES.md`."]
    return "\n".join(L) + "\n"


def gates_md(n: int, cells, schet: dict) -> str:
    d = S.docs(n)
    ctl = json.loads((d / "KONTROL.json").read_text(encoding="utf-8"))
    oh = json.loads((d / "OHRANA.json").read_text(encoding="utf-8"))
    kr = schet["krugi"].get(str(n), {})
    g = [("G1", "карточка круга закоммичена до регистрации; sha записана", f"python3 -m models_v2.gl3v.harj_centr --krug {n} --check", "ok", f"KARTA.json: sha карточки {S.card_sha(n)[:16]}; клеток {len(cells)}"),
         ("G2", "все пары (id, h) и (id.T2019, h) зарегистрированы до счёта", "ct_reg.check (входит в --check)", "нарушений 0", f"пар карточки {len(S.pairs(cells))}; регистраций в реестре {kr.get('pary_zaregistrirovano')}"),
         ("G3", "движок воспроизводит ряды K11.Jl15 побитно (dev, full, тест 2019)", "KONTROL.json (входит в --check)", "ok у всех", f"побитно {sum(ctl.values())} из {len(ctl)}"),
         ("G4", "full и тест 2019 — только после DEV.csv + sha256", "DEV.sha256 = sha256(DEV.csv)", "совпадает", f"sha {(d / 'DEV.sha256').read_text().strip()[:16]}"),
         ("G5", "тексты и числа воспроизводятся из таблиц и пересчёта", f"--krug {n} --check", "ok", "STUPENI.csv, VYBOR.md, REZULTAT.md равны пересборке"),
         ("G6", "счётчики круга = реестр; итог = начало + сумма кругов", "SCHET.json = вывод из REESTR.csv", "равны", f"full {kr.get('full_v_kruge')}/{kr.get('full_nakopl')}; тест 2019 {kr.get('t2019_v_kruge')}/{kr.get('t2019_nakopl')}"),
         ("G7", "охрана: запрещённых путей не открыто, дат позже 03.02.2026 нет", "OHRANA.json (входит в --check)", "0 запрещённых", f"открыто файлов {oh['n_opened']}, запрещённых {oh['n_forbidden']}")]
    L = [f"# GATES круга {n} (центрирование)", ""]
    for i, t, ch, ex, ev in g:
        L += [f"## {i} — {t}", f"CHECK: `{ch}`", f"EXPECT: {ex}", f"EVIDENCE: {ev}", ""]
    return "\n".join(L)


def build(n: int, cells, rows: list, bad: list, schet: dict) -> dict:
    """Все тексты круга по строкам `STUPENI` (список словарей) круга и таблицам прежних кругов; `schet` — счётчики из реестра."""
    return texts_of(n, stupeni_text(rows), len(cells), bad, schet)


def texts_of(n: int, stupeni: str, n_cells: int, bad: list, schet: dict) -> dict:
    """Тексты круга n по тексту его `STUPENI.csv`; сам `STUPENI.csv` возвращается без изменений (побитно)."""
    cur = pd.read_csv(io.StringIO(stupeni), dtype={"lagi": str})
    df = N.load_circles(n, replace={n: cur})
    comp = N.computed(df)
    return {"STUPENI.csv": stupeni, "VYBOR.md": vybor_md(n, df, comp, n_cells, bad), "REZULTAT.md": rezultat_md(n, df, comp, schet)}


def teksty(n: int, cells) -> dict:
    """Пересборка текстов круга без пересчёта: `STUPENI.csv` читается с диска как есть (не переписывается). Недопущенных клеток нет, если строк в `STUPENI.csv` столько же, сколько клеток; иначе — отказ."""
    text = (S.docs(n) / "STUPENI.csv").read_text(encoding="utf-8")
    if len(pd.read_csv(io.StringIO(text))) != len(cells):
        S.die(f"круг {n}: строк в STUPENI.csv не равно числу клеток — есть недопущенные, тексты пересобирает только --all/--check")
    return texts_of(n, text, len(cells), [], schet_now())


def write_teksty(n: int) -> list:
    """`--krug N --teksty`: переписывает `VYBOR.md`, `REZULTAT.md`, `GATES.md` круга из `STUPENI.csv` на диске; ряды, реестр, `SCHET.json`, `STUPENI.csv` не затрагиваются; считать нечего (счётные модули не вызываются)."""
    cells, d = S.read_cells(n), S.docs(n)
    if not (d / "REZULTAT.md").exists():
        S.die(f"круг {n}: выходов ещё нет — сначала --all (--teksty только пересобирает посчитанный круг)")
    b = teksty(n, cells)
    for name in ("VYBOR.md", "REZULTAT.md"):
        (d / name).write_text(b[name], encoding="utf-8")
    (d / "GATES.md").write_text(gates_md(n, cells, schet_now()), encoding="utf-8")
    return [f"HARJ CENTR K{n}: тексты пересобраны без пересчёта (STUPENI.csv не тронут): " + b["REZULTAT.md"].splitlines()[0]]


def schet_now() -> dict:
    return json.loads(RE.schet_text())
