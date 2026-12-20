"""Refresh a separate follow-up to SEL.md. Use only consecutive completed DEV receipts."""
import argparse
import json
import re
from hashlib import sha256
import pandas as pd

from audit import panel, evaluate, limits, summary
from inputs import (HERE, BASE, BLOCK, KEY, EPS, sources, series, digest, legacy, calendar,
                    controls, prior_breadth, need, equal, INPUTS)


def receipts():
    previous = BASE/"waves_1134/results10/RECEIPT.json"
    files = []
    for path in HERE.parent.glob("results*/RECEIPT.json"):
        match = re.fullmatch("results([1-9][0-9]*)", path.parent.name)
        if match:
            files.append((int(match[1]), path))
    found = []
    for k, path in sorted(files):
        rc = json.loads(path.read_text())
        if rc.get("completed") is not True:
            continue
        need(k == len(found)+1 and not (path.parent/"STOP.json").exists(), "receipt sequence")
        before = 272801 + (k-1)*2700
        need(rc["evaluated"] == 2700 and rc["counter_before"] == before and
             rc["counter_after"] == before+2700 and rc["distinct54"] == 50, path)
        need(rc["panels"] == 0 and not rc["final_admission"] and
             rc["max_metric"] < 1e-11 and rc["max_pred"] < 1e-10, path)
        intent = path.parent/"INTENT.json"
        need(digest(intent) == rc["outputs"][intent.name], intent)
        meta = json.loads(intent.read_text())
        need(meta["wave"] == k and meta["prior"] == digest(previous) and meta["before"] == before, intent)
        previous = path
        found.append(rc)
    need(found, "no completed DEV series")
    return found


def validate(book, personal, decisions, names, latest):
    y = book[~book.block.str.contains("Q")].set_index(KEY).sort_index()
    p = personal.join(names, on=BLOCK+["ticker"])
    equal(p.delta+17*(p.lj_name-p["limit"]), p.gap)
    need((p.n == p["size"]).all() and (p.better == (p.gap < -EPS)).all(), "personal loss")
    need(not p.duplicated(KEY+["ticker"]).any(), "personal duplicate")
    g = p.groupby(KEY)
    need((g.size() == 17).all() and g.size().index.equals(y.index), "personal grid")
    equal(g.delta.mean(), y.delta)
    equal(book.loss-book.best, book.gap)
    equal(book.loss-book.lj, book.delta)
    win = ((book.loss + EPS < book.best) & (book.rmse <= book.r) &
           (book.mae <= book.m) & (book.active >= 9))
    need((book.win == win).all(), "block")
    past = book[book.block.str.contains("Q")].groupby(KEY).win.agg(["sum", "size"])
    z = decisions.set_index(KEY).sort_index()
    need(z.index.equals(y.index) and (z.quarters == past["sum"]).all() and
         (z.total == past["size"]).all(), "quarters")
    need((z.outer == y.win).all() and (z.breadth == g.better.sum()).all(), "external")
    need((z.passed == ((z.breadth >= 9) & z.outer.eq(1) & (4*z.quarters >= 3*z.total))).all(), "gate")
    for j, rc in enumerate(latest):
        start = 1634+j*50
        part = z.loc[start:start+49]
        elig = part.groupby("round").passed.sum()
        need(len(part) == 300 and part.passed.sum() == rc["passed"] and
             elig[elig == 6].index.tolist() == rc["eligible"], start)
    return z


def collect(latest):
    index = sources()
    old, groups = legacy(index[index.scope == "legacy"])
    refs, names = controls(old, groups)
    new = pd.DataFrame([dict(round=n, directory=f"waves_1634/results{1+(n-1634)//50}")
                        for n in range(1634, 1634+50*len(latest))])
    grid = pd.concat([index[index["round"] >= 844][new.columns], new], ignore_index=True)
    t, tasks, decisions = series(grid)
    need(set(t["round"]) == set(grid["round"]), "missing round")
    calendar(pd.concat([old, t[old.columns.difference(["days"])]], ignore_index=True))
    signatures = t.sort_values(BLOCK).groupby("round").sha256.agg("".join)
    need(signatures.nunique() == len(grid), "duplicate DEV54")
    t = t.join(refs, on=BLOCK)
    verdict = validate(t, tasks, decisions, names, latest)
    old = old.join(refs, on=BLOCK)
    prev = panel(old, prior_breadth(old, groups, names))
    return panel(t, verdict), panel(t, verdict, warm=True), prev


def outputs(latest):
    compatible, warm, history = collect(latest)
    recent = compatible[compatible["round"] >= 1634]
    end = int(recent["round"].max())
    bound = limits(recent, compatible).replace({"scope": {"main":"new", "extended":"all"}})
    common = ["round", "year", "h", "history", "loss", "breadth", "Q", "M", "D", "X"]
    pooled = pd.concat([history[common], compatible[common]], ignore_index=True)
    rows, families = [], []
    for name, x in [("new", recent), ("all", compatible), ("archive", pooled)]:
        evaluate(rows, name, x)
        evaluate(rows, name+"_hist", x, dedup=True)
    for name, x in [("new", warm[warm["round"] >= 1634]), ("all", warm)]:
        evaluate(rows, name+"_warm", x)
    evaluate(families, "waves", compatible, grouping="wave")
    evaluate(families, "tens_new", recent, grouping="ten")
    evaluate(families, "waves_new", recent, grouping="wave")
    groups = pd.DataFrame(families)
    table = pd.DataFrame(rows).drop(columns="group")
    stability = summary(groups)
    data = {"limits":bound, "rank":table, "groups":groups, "stability":stability}
    files = {}
    code = sha256(b"".join((HERE/f).read_bytes() for f in ["current.py","audit.py","inputs.py"])).hexdigest()[:12]
    stamp = sha256(json.dumps(INPUTS, sort_keys=True).encode()).hexdigest()[:12]
    for key, df in data.items():
        for col in df.columns:
            if col.startswith("gain_"):
                df.loc[df[col].abs() < 1e-14, col] = 0.
        out = df.assign(status="DEV", through=end, code=code, inputs=stamp)
        files["current_"+key+".csv"] = out.to_csv(index=False, float_format="%.10f", lineterminator="\n")
    files["CURRENT.md"] = report(end, table, bound, stability, len(history)//6)
    return files


def fmt(x, digits=3):
    if pd.isna(x):
        return "—"
    if abs(x) < .5*10**(-digits):
        return "0"
    return f"{x:+.{digits}f}".replace(".", ",").replace("-", "−")


def report(end, rank, bound, stability, older):
    size = end-1633
    total = end-843
    text = [
        f"# Отбор по кварталам. Обновление по круг {end}",
        "",
        f"Новые серии 1634–{end} содержат {size} процедур. Сопоставимый отбор 844–{end} охватывает {total}. "
        f"Проверено {total*6} решений по двум ветвям и трём горизонтам. "
        f"В архиве для сравнения по QLIKE и годовой широте ещё {older} наборов, включая контроли. "
        "Состав 1–1633, границы сопоставимости и определения сохранены в [первом аудите](SEL.md).",
        "",
        "Учитываются только завершённые серии по 50 с подтверждённой цепочкой квитанций. "
        "Ветви используют 2015 → 2016 и 2015–2017 → 2018 раздельно. "
        "Широта побед по 17 бумагам доступна только как годовой исход. "
        "Данные DEV изучались многократно, родственные процедуры зависимы.",
        "",
        "## Граница при выборе одной процедуры",
        "",
        "Числа показывают прохождение отдельных условий и их пересечений. В последнем столбце "
        "один и тот же номер проходит обе ветви на указанном горизонте. Требования сохранены.",
        "",
        "|Срез|h|DEV|Год|Широта ≥9|Оба|Кварталы|Все условия|Обе ветви|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in bound.itertuples():
        name = "Новые" if r.scope == "new" else "Все"
        text.append(f"|{name}|{r.h}|{r.year}|{r.year_win}|{r.width9}|{r.joint}|{r.quarter_gate}|"
                    f"{r.passed}|{r.both_pass}|")
    if not bound.both_pass.any():
        text += ["", "**Даже при знании исходов сортировка этого пула не даёт прохождения обеих ветвей ни на одном h.**"]
    else:
        text += ["", "Есть прохождение двух ветвей хотя бы на одном h. Оно требует отдельной проверки. Итогового допуска нет."]
    text += ["", "## Проверка ранжирования", "",
             "Спирмен с качеством внешнего года. Плюс выгоден. W считает полные квартальные победы, "
             "M оценивает среднюю QLIKE, D усредняет положительную часть разрыва к лучшему из 25, "
             "X берёт худший разрыв. У W отдельно показаны связь с годовой широтой и экономия годовой QLIKE "
             "верхних 10% против среднего своего среза. Ничьи делят вес поровну. Прочерк означает отсутствие "
             "разброса. При постоянном W экономия равна нулю по построению.",
             "", "|Срез|h|DEV|W|M|D|X|W и широта|Экономия W|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for scope, name in [("new","Новые"), ("all","Все")]:
        for (h, year), x in rank[rank.scope == scope].groupby(["h", "year"]):
            s = x.set_index("factor")
            vals = [fmt(s.loc[k, "rho_loss"]) for k in ("W", "M", "D", "X")]
            vals += [fmt(s.loc["W", "rho_breadth"]), fmt(s.loc["W", "gain_loss"], 6)]
            text.append(f"|{name}|{h}|{year}|"+"|".join(vals)+"|")
    text += ["", "## Перенос между календарями и внутри серий", ""]
    for h in (1, 5, 22):
        s = rank[(rank.scope == "new") & (rank.h == h)]
        both = [k for k, x in s.groupby("factor") if ((x.rho_loss > 0) & (x.gain_loss > 1e-12)).all()]
        flags = ", ".join(both)
        phrase = (f"В новых сериях оба года дают положительный ранг и экономию у верхних 10% по {flags}."
                  if flags else "В новых сериях ни один фактор не даёт положительного ранга и экономии у верхних 10% в обоих годах.")
        g = stability[(stability.scope == "waves") & (stability.h == h) & (stability.factor == "W")]
        pairs = " и ".join(fmt(v) for v in g.sort_values("year").median_rho_loss)
        x = s[s.factor == "W"].sort_values("year")
        v = x.iloc[-1]
        width = " и ".join(str(int(k)) for k in x.distinct)
        best = fmt(s[(s.year == 2018) & (s.factor == "M")].iloc[0].gain_loss, 6)
        text.append(f"- h{h}. {phrase} Число различных W за 2016 и 2018 равно {width}. "
                    f"В 2018 экономия при отборе по W равна {fmt(v.gain_loss,6)}, по M {best}. "
                    f"Медиана корреляции W с качеством внутри всех серий за 2016 и 2018 равна {pairs}.")
    text += ["", "Эта проверка описывает архив. Противоположные знаки общего и внутрисерийного ранга "
             "предупреждают, что различия серий могут скрывать слабый отбор близких вариантов. "
             "При нулевом разбросе фактор не различает кандидатов. "
             "Q учитывает победы только по QLIKE, A измеряет охват изменений прогнозов.",
             "", "[Граница](current_limits.csv) · [Ранги и экономия](current_rank.csv) · "
             "[Каждая серия и новые десятки](current_groups.csv) · [Устойчивость](current_stability.csv). "
             "Срез new начинается с 1634, all с 844, archive дополнительно включает сопоставимые потери 591–842. "
             "Суффикс _hist уравнивает суммарный вес одинаковых историй, _warm пересчитывает признаки без 2015Q1. "
             "Исходные флаги допуска сохраняют все кварталы.",
             "", "Обновление и побайтная проверка из этого каталога", "", "~~~sh",
             "python3 -B -W error current.py --write", "python3 -B -W error current.py", "~~~", ""]
    return "\n".join(text)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    latest = receipts()
    result = outputs(latest)
    need(receipts() == latest, "completed batches changed during audit")
    for name, value in result.items():
        path = HERE/name
        buf = value.encode()
        if args.write:
            path.write_bytes(buf)
        need(path.read_bytes() == buf, f"stale {name}")
    print("CURRENT verified through", 1633+50*len(latest), "series", len(latest))


if __name__ == "__main__":
    main()
