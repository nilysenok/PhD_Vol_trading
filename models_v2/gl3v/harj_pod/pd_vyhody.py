"""HARJ-POD: выходы круга — `VYBOR.md`, `REZULTAT.md`, `STUPENI.csv`, `GATES.md`, обновление `LUCHSHAYA.json` и `SCHET.json`. Все числа читаются из `DEV.csv`, `FULL.csv`, `T2019.csv` круга (не из памяти), поэтому
тексты воспроизводимы: `--check` строит их заново и сверяет с записанными. Прежняя лучшая клетка круга — копия `LUCHSHAYA_DO.json`, счётчики круга — `SCHET_KRUGA.json` (пишутся до текстов)."""
from __future__ import annotations

import json

import pandas as pd

from . import pd_metr as M, pd_reg as R, pd_shagi as SH, pd_spec as S, pd_vybor as V

H = S.HORIZONS
TEXTS = ("VYBOR.md", "REZULTAT.md", "STUPENI.csv")
LUCH, SCHET = lambda: S.DOCS_BASE / "LUCHSHAYA.json", lambda: S.DOCS_BASE / "SCHET.json"  # noqa: E731


def rd(n: int, name: str) -> pd.DataFrame:
    return pd.read_csv(S.docs(n) / name, comment="#")


def val(df: pd.DataFrame, cid: str, h: int, col: str) -> float:
    return float(df[(df["id"] == cid) & (df["h"] == h)][col].iloc[0])


def cells_numbers(n: int, cells) -> tuple:
    """([клетки в формате `pd_vybor.make`], таблицы): допущенные клетки с тремя горизонтами во всех трёх таблицах; остальные — в `bad`."""
    dev, full, test = rd(n, SH.DEV_CSV), rd(n, SH.FULL_CSV), rd(n, SH.TEST_CSV)
    out, bad = [], []
    for k, c in enumerate(cells):
        if all(bool(t[(t["id"] == c.id) & (t["h"] == h)]["adm"].iloc[0]) for t in (dev, full, test) for h in H):
            out.append(V.make(c.id, {h: val(full, c.id, h, "m17_full") for h in H}, {h: val(test, c.id, h, "m17_test2019") for h in H}, {h: val(dev, c.id, h, "m17_dev") for h in H}, k, n))
        else:
            bad.append(c.id)
    return out, bad, (dev, full, test)


def f(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def band_text(b: int) -> str:
    return "ни одна (D > 5 %)" if b == 0 else f"{b}-я (D ≤ {f(S.BANDS[b - 1], 0)} %)"


def stupeni(n: int, cells, num: list, tabs: tuple) -> str:
    dev, full, test = tabs
    by, rows = {c["id"]: c for c in num}, []
    for c in cells:
        if c.id not in by:
            continue
        x = by[c.id]
        dv = M.deviations(x["full"], x["test"])
        row = {"id": c.id, "круг_источник": c.istochnik or f"K{n}", "forma": c.lam, "skachki": "+".join(c.jcols) or "0", "okna": "nep" if c.nov else "per", "okno_let": c.okno_let or "ras", "pereocenka": c.pereocenka}
        for h in H:
            row.update({f"dev_h{h}": x["dev"][h], f"full_h{h}": x["full"][h], f"test2019_h{h}": x["test"][h], f"otkl_full_h{h}_%": dv[("F", h)], f"otkl_test2019_h{h}_%": dv[("T", h)],
                        f"D1_девяти_годовых_h{h}": val(full, c.id, h, "D1_девяти_годовых"), f"D_h{h}": M.dist_h(x["full"], x["test"], h), f"zameny_full_h{h}": int(val(full, c.id, h, "repl")),
                        f"zameny_test2019_h{h}": int(val(test, c.id, h, "repl")), f"full_bez_zamen_h{h}": val(full, c.id, h, "m17_full_bez_zamen"), f"val2018_h{h}": val(test, c.id, h, "m17_val2018")})
        row.update({"D_%": x["D"], "R": x["R"], "planka": M.band(x["D"])})
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False)


def vybor_md(n: int, sel: dict, bad: list) -> str:
    m, sc = sel["main"], sel["second"]
    L = [f"# Выбор круга {n} (правило журнала, «Блок 4», п. 3 и 5; записано до счёта)", "",
         "Лучше клетка с меньшей D (наибольшее по модулю из шести отклонений). Если D отличается от наименьшей меньше чем на 0,1 п.п. — лучше меньшая R = Σ_h М17_dev / цель_full_h. Пул — клетки круга и лучшая клетка прежних кругов.", "",
         "| id | откуда | D, % | R | планка |", "|---|---|---|---|---|"]
    L += [f"| {c['id']} | {'круг ' + str(n) if c['krug'] == n else 'прежний круг ' + str(c['krug'])} | {f(c['D'], 3)} | {f(c['R'], 5)} | {band_text(M.band(c['D']))} |" for c in sorted(sel["cells"], key=lambda c: (c["D"], c["R"]))]
    L += ["", f"Группа равенства (D меньше наименьшей меньше чем на 0,1 п.п.): {', '.join(c['id'] for c in sel['group'])}.", f"**Выбрана: {m['id']}** (D = {f(m['D'], 3)} %, R = {f(m['R'], 5)}).", ""]
    L += [f"Не допущены (не считаются): {', '.join(bad)}.", ""] if bad else []
    L += ["## Вторая картина (по горизонтам, справочно)", "", "| h | клетка с наименьшей D_h | D_h, % |", "|---|---|---|"]
    L += [f"| {h} | {c['id']} | {f(M.dist_h(c['full'], c['test'], h), 3)} |" for h, c in sc["by_h"].items()]
    L += ["", f"Наибольшая D_h этих клеток {f(sc['D2'], 3)} % против D основной {f(m['D'], 3)} %: " + ("**заметно ближе (> 0,5 п.п.) — показываются обе картины, выбирает владелец.**" if sc["show"] else "заметно ближе нет — вторая картина не показывается как отдельный выбор.")]
    return "\n".join(L) + "\n"


def counters(n: int, cells, schet: dict) -> dict:
    full = rd(n, SH.FULL_CSV)
    new = int(sum(bool(r["новый_просмотр"]) and r["adm"] and pd.notna(r.get("m17_full")) for r in full.to_dict("records")))
    t = len(cells) * len(H)
    seen = set(schet["pary_t2019"])
    fresh = [f"{c.t2019_id}.h{h}" for c in cells for h in H if f"{c.t2019_id}.h{h}" not in seen]
    return {"krug": n, "full_v_kruge": new, "full_nakopl": schet["full"] + new, "t2019_v_kruge": t, "t2019_nakopl": schet["t2019"] + t, "t2019_povtor_par": t - len(fresh), "t2019_unikalnyh_nakopl": len(seen) + len(fresh), "novye_pary_t2019": fresh}


def rezultat_md(n: int, cells, sel: dict, cnt: dict, tabs: tuple, num: list) -> str:
    m, pr = sel["main"], sel["gain"]
    first = f"Лучшая клетка: {m['id']}, D = {f(m['D'], 2)} %, планка: {band_text(M.band(m['D']))}; круг улучшил наименьшую D больше чем на 0,1 п.п.: " + ("нет данных о прежней лучшей" if pr is None else f"{'да' if sel['improved'] else 'нет'} (прежняя лучшая {f(pr + sel['dmin_circle'], 2)} %, лучшая в круге {f(sel['dmin_circle'], 2)} %, выигрыш {f(pr, 2)} п.п.)") + "."
    L = [first, "", f"# Круг {n} (попытка {n}): шесть чисел, отклонения от целей, мера близости", "", "Цели: full 0,480; 0,740; 0,900 · тест 2019 (отдельный прогон) 0,297; 0,413; 0,456. D — наибольшее по модулю из шести отклонений.", "",
         "| id | F1 | F5 | F22 | T1 | T5 | T22 | откл F1 | откл F5 | откл F22 | откл T1 | откл T5 | откл T22 | D, % | R | планка |", "|" + "---|" * 16]
    for c in sorted((c for c in num), key=lambda c: (c["D"], c["R"])):
        dv = M.deviations(c["full"], c["test"])
        L.append(f"| {c['id']} | " + " | ".join(f(c["full"][h], 4) for h in H) + " | " + " | ".join(f(c["test"][h], 4) for h in H) + " | " + " | ".join(f(dv[k], 1) for k in [("F", h) for h in H] + [("T", h) for h in H]) + f" | {f(c['D'], 2)} | {f(c['R'], 4)} | {M.band(c['D'])} |")
    L += ["", "## Счётчики", "", f"- номер попытки (карточки): {n}", f"- просмотров full в круге: {cnt['full_v_kruge']}; накопленно: {cnt['full_nakopl']}",
          f"- просмотров теста 2019 в круге: {cnt['t2019_v_kruge']} (из них повтор прежних пар: {cnt['t2019_povtor_par']}); накопленно (акты): {cnt['t2019_nakopl']}; уникальных пар: {cnt['t2019_unikalnyh_nakopl']}",
          "", "Подробности: `STUPENI.csv` (шесть чисел, отклонения, D, D_h, R, замены фильтром full и тест, М17 full без замен, валидация 2018, среднее девяти годовых), `VYBOR.md`."]
    return "\n".join(L) + "\n"


def build(n: int, cells) -> dict:
    """Все тексты круга из файлов круга: DEV/FULL/T2019, `LUCHSHAYA_DO.json`, `SCHET_KRUGA.json`."""
    num, bad, tabs = cells_numbers(n, cells)
    prior = json.loads((S.docs(n) / "LUCHSHAYA_DO.json").read_text(encoding="utf-8"))
    prior = {**prior, "full": {int(k): v for k, v in prior["full"].items()}, "test": {int(k): v for k, v in prior["test"].items()}, "dev": {int(k): v for k, v in prior["dev"].items()}}
    cnt = json.loads((S.docs(n) / "SCHET_KRUGA.json").read_text(encoding="utf-8"))
    sel = V.select(num, prior)
    return {"VYBOR.md": vybor_md(n, sel, bad), "REZULTAT.md": rezultat_md(n, cells, sel, cnt, tabs, num), "STUPENI.csv": stupeni(n, cells, num, tabs), "_sel": sel, "_cnt": cnt}


def gates_md(n: int, cells, b: dict) -> str:
    cnt, sel = b["_cnt"], b["_sel"]
    ctl = json.loads((S.docs(n) / SH.KONTROL).read_text(encoding="utf-8"))
    mx = max(v.get("max_rel_f", 0.0) for v in ctl.values())
    g = [("G1", "карточка круга (KLETKI.csv + KARTOCHKA.md) существует, sha записана", f"python3 -m models_v2.gl3v.harj_pod.pd_komanda --krug {n} --check", "ok", f"KARTA.json: sha {S.card_sha(n)[:16]}; клеток {len(cells)}"),
         ("G2", "все пары (id, h) и (id.T2019, h) зарегистрированы до счёта", "pd_reg.check (входит в --check)", "нарушений 0", f"пар карточки {len(S.pairs(cells))}; строк реестра {R.counts(cells)}"),
         ("G3", "движок воспроизводит готовые ряды до 1e-9", "KONTROL.json (входит в --check)", "ok у всех", f"случаев {len(ctl)}; наибольшее относительное расхождение {mx:.2e}"),
         ("G4", "full и тест 2019 — только после DEV.csv + sha256", "DEV.sha256 = sha256(DEV.csv)", "совпадает", f"sha {(S.docs(n) / SH.DEV_SHA).read_text().strip()[:16]}"),
         ("G5", "выбор по правилу журнала и тексты воспроизводятся из таблиц", f"--krug {n} --check", "ok", f"выбрана {sel['main']['id']}, D = {f(sel['main']['D'], 3)} %"),
         ("G6", "счётчики круга и накопленные", "SCHET_KRUGA.json = запись в SCHET.json", "равны", f"full {cnt['full_v_kruge']}/{cnt['full_nakopl']}; тест 2019 {cnt['t2019_v_kruge']}/{cnt['t2019_nakopl']}")]
    L = [f"# GATES круга {n} (подводка)", ""]
    for i, t, ch, ex, ev in g:
        L += [f"## {i} — {t}", f"CHECK: `{ch}`", f"EXPECT: {ex}", f"EVIDENCE: {ev}", ""]
    return "\n".join(L)


def cmd_out(n: int, cells) -> list:
    """Выходы круга; обновляет общие `LUCHSHAYA.json` и `SCHET.json` один раз (повтор — отказ)."""
    R.need_registered(n, cells)
    SH.dev_gate(n)
    d = S.docs(n)
    if (d / "REZULTAT.md").exists() or str(n) in json.loads(SCHET().read_text(encoding="utf-8")).get("krugi", {}):
        S.die(f"выходы круга {n} уже записаны")
    for name in (SH.FULL_CSV, SH.TEST_CSV):
        if not (d / name).exists():
            S.die(f"нет {name}: выходы — после full и теста 2019")
    schet = json.loads(SCHET().read_text(encoding="utf-8"))
    (d / "LUCHSHAYA_DO.json").write_text(LUCH().read_text(encoding="utf-8"), encoding="utf-8")
    (d / "SCHET_KRUGA.json").write_text(json.dumps(counters(n, cells, schet), ensure_ascii=False, indent=1), encoding="utf-8")
    b = build(n, cells)
    for name in TEXTS:
        (d / name).write_text(b[name], encoding="utf-8")
    (d / "GATES.md").write_text(gates_md(n, cells, b), encoding="utf-8")
    cnt, m = b["_cnt"], b["_sel"]["main"]
    schet.update({"full": cnt["full_nakopl"], "t2019": cnt["t2019_nakopl"], "pary_t2019": schet["pary_t2019"] + cnt["novye_pary_t2019"]})
    schet.setdefault("krugi", {})[str(n)] = {k: v for k, v in cnt.items() if k != "novye_pary_t2019"}
    SCHET().write_text(json.dumps(schet, ensure_ascii=False, indent=1), encoding="utf-8")
    prior = json.loads(LUCH().read_text(encoding="utf-8"))
    if m["id"] != prior["id"]:
        LUCH().write_text(json.dumps({"id": m["id"], "krug": n, "full": m["full"], "test": m["test"], "dev": m["dev"], "D": m["D"], "R": m["R"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    return b["REZULTAT.md"].splitlines()[:1]
