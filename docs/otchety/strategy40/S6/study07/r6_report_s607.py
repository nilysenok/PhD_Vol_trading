"""Generate review exhibits in memory from a verified S6-07 aggregate dictionary."""
from decimal import Decimal as D
from peer6_totals_s607 import NAMES,PRIMARY,CONDITIONAL,BOTH,Index,require,matching,total,one,integer
from r6_funding_s607 import PARTS


def value(x,mult=1,places=4):
    if x is None or x=="":
        return "—"
    z=D(x)*mult
    require(z.is_finite(),"non-finite display")
    if z==0:
        return "0"
    text=f"{z:.{places}f}"
    return (text if D(text)!=0 else f"{z:.3E}").replace(".",",").replace("-","−")


def pp(x):
    return value(x,100)


def bp(x):
    return value(x,10000)


def line(fields):
    cells=list(map(str,fields))
    require(all("|" not in s and "\n" not in s for s in cells),"table token")
    return "| "+" | ".join(cells)+" |"


def table(columns,rows):
    cols=columns.split("/")
    result=[line(cols),line(["---"]*len(cols))]
    for row in rows:
        require(len(row)==len(cols),"wrong row length")
        result.append(line(row))
    require(len(result)>2,"empty table")
    return result


def group_value(rows,groups,key):
    return total([r for r in rows if r["group"] in groups],key)


def coverage(data):
    for center in PRIMARY:
        primary=matching(data["tests"],center=center)
        same=[r for r in data["support"] if r["center"] in (center,"E_"+center)]
        decisions={r["stage"] for r in primary}
        require(len(decisions)==1,"one decision")
        yield (center,sum(r["status"]=="PASS" for r in same),len(same),sum(r["passed"]=="True" for r in primary),
               sum(r["passed"]=="False" for r in primary),sum(r["passed"]=="" for r in primary),
               primary[0]["unstable"],decisions.pop())


def targets(data):
    for p in ("REF","A","B","C","E_A","E_B","E_C"):
        row=one(data["scores"],p=p,view="primary")
        q=one(data["ranked"],path=p,part="R")
        w=one(data["trimmed"],path=p,part="R",pct=5)
        require(abs(D(row["without_best5"])-D(w["sharpe"]))<=D("2e-12"),"W5 terminal")
        yield [p,q["buys"],*[value(row[k]) for k in ("sharpe_ew","dohodnost_pct","prosadka_pct",
                "dolya_pribylnyh_dnej_pct","ekspoziciya_pct","without_best5")],pp(q["K5"])]


def entries(data):
    for p in (*PRIMARY,*("E_"+x for x in PRIMARY)):
        for t in PARTS:
            key=dict(path=p,part=t)
            g=one(data["amounts"],group="DAY",**key)
            prompt=one(data["amounts"],group="prompt",**key)
            r=one(data["threshold"],**key)
            yield (p,t,g["buys"],value(g["unit"]),value(g["paid"]),value(g["hurdle"]),
                   pp(g["net"]),pp(g["xs"]),pp(prompt["daily_xs"]),value(r["target"]),
                   pp(r["balance"]),pp(r["stress1"]),pp(r["stress5"]))


def prices(data):
    for a,b in CONDITIONAL:
        for t in BOTH:
            key=dict(a=a,control=b,part=t)
            d=one(data["matched"],**key)
            u=one(data["sensitivity"],axis="move",omission="all",**key)
            v=one(data["sensitivity"],axis="net",omission="all",**key)
            yield (a,b,t,d["weight"],v["left_dates"],v["right_dates"],value(u["original"]),
                   value(v["original_m1"]),value(v["original_m2"]),value(v["original"]),
                   value(v["original_upper"]),value(u["original_upper"]))


def controls(data):
    for a,items in PRIMARY.items():
        for b in items.split():
            key=dict(a=a,control=b,part="R")
            info=one(data["lists"],**key)
            effects={r["metric"]:D(r["delta"]) for r in matching(data["effects"],**key)}
            yield (a,b,info["added"],info["lost"],pp(effects["move"]),pp(effects["gross"]),
                   pp(-effects["fee"]),pp(effects["net"]),pp(effects["xs"]),pp(effects["K5"]),
                   info["status"],pp(info["upper_xs"]),pp(info["upper_K5"]))


def displaced(data):
    direct=("failed_day","sold_day","held_day")
    for a in PRIMARY:
        for t in PARTS:
            key=dict(path="E_"+a,part=t)
            rows=matching(data["substitution"],**key)
            bridge=one(data["entry_bridge"],**key)
            yield (a,t,bridge["direct"],bridge["direct_dates"],bridge["direct_tickers"],
                   pp(group_value(rows,direct,"net_day")),pp(-group_value(rows,direct,"net_old")),
                   pp(group_value(rows,("other_day",),"net_day")),
                   pp(group_value(rows,("chain_gain","chain_loss"),"net")),
                   pp(group_value(rows,("common",),"net")),pp(bridge["net_carry"]),
                   pp(bridge["net_financial"]),pp(bridge["xs_financial"]),bridge["status"])


def cash(data):
    for p in NAMES:
        r=one(data["reservation"],path=p,part="R")
        q=one(data["ranked"],path=p,part="R")
        k=integer(r["requests"])
        yield (p,k,q["buys"],k-integer(q["buys"]),r["pending"],r["marked"],r["negative"],
               pp(r["deficit"]),pp(r["final"]),pp(q["fee"]),pp(q["rf"]),pp(q["net"]),pp(q["xs"]))


def overlap(data):
    for a in PRIMARY:
        p="E_"+a
        j=NAMES.index(p)
        for t in PARTS:
            k=dict(i=0,j=j,part=t)
            basis=one(data["P"],field="overlap",**k)
            o=one(data["O"],**k)
            z=one(data["joint"],**k)
            x=one(data["scaled"],a=p,control="REF",part=t)
            row=one(data["ranked"],path=p,part=t)
            ref=one(data["ranked"],path="REF",part=t)
            yield (p,t,basis["n"],o["dates"],o["loss_dates"],z["joint"],z["dates"],
                   pp(D(row["xs"])-D(ref["xs"])),pp(x["net"]),pp(x["xs"]),pp(x["K5"]))


def path_to_entry(data):
    for p in PRIMARY:
        for t in BOTH:
            key=dict(path=p,part=t)
            f=matching(data["funnel"],**key)
            price=matching(data["price"],**key)
            def mean(leg):
                r=one(price,leg=leg)
                n=integer(r["n"])
                return bp(D(r["sum"])/n if n else None)
            yield (p,t,*[one(f,stage=k)["n"] for k in ("Q","right","free","submitted","buy","sold","prompt")],
                   one(price,leg="waiting")["n"],mean("decision_H2"),mean("entry_gap"),
                   mean("entry_C14"),mean("entry_H2"))


def exact_high(data):
    for t in BOTH:
        for stage in ("Q","BH","BL","B"):
            r=one(data["highs"],part=t,stage=stage,ticker="all")
            yield (t,stage,*[r[k] for k in ("n","dates","papers","equal","flat1","flat2","flat_both","only_flat")])


def robustness(data):
    for a,b in CONDITIONAL:
        for t in BOTH:
            for axis in ("move","net"):
                sample=matching(data["sensitivity"],a=a,control=b,part=t,axis=axis)
                g=one(sample,omission="all")
                variants=[r for r in sample if r is not g]
                changed=sum(r["original_sign"]!=g["original_sign"] and r["original_sign"]!=""
                            for r in variants)
                positive=sum(integer(r["original_sign"],-1,1)>0 for r in variants if r["original_sign"])
                yield (a,b,t,axis,g["weight"],g["original_positive_mass"],value(g["original"]),len(variants),
                       positive,changed,sum(r["stable"]=="False" for r in variants),sum(not r["original_sign"] for r in variants))


EXHIBITS=(
    ("Охват и решения","Ветвь/Достаточно/Всего групп/За/Против/Нет оценки/Смена знака/Итог",coverage,
     "Проверки обеих частей и двух режимов. Отсутствие оценки учитывается отдельно от нулевой разности."),
    ("Книги за весь срок","Книга/Входы/Шарп/За год, %/Просадка, %/Дни в плюсе, %/Загрузка, %/W5/K5, п.п.",targets,
     "W5 сверяется по результату после снятия пяти процентов. K5 показывает оставшуюся прибыль."),
    ("Покупки дня","Книга/Часть/Входы/Валовая/Плата/Порог X/net/X/В срок X/Цель/Итог X/+1/+5",entries,
     "Валовая, комиссия и порог X даны в б.п. на вход по части покупки. Дневные net и X — п.п. по той же оси. "
     "В срок X относится к начислениям при выходе в 17:20. Цель в б.п. на покупку и итог X в п.п. "
     "учитывают перенос и у E_ разность с REF. Последние две колонки добавляют 1 и 5 б.п. на оплаченную сторону."),
    ("От сигнала к покупке","День/Часть/Q/Право/Свободно/Подано/Вход/Продано/В срок/Есть 15/Отрыв/Разрыв/После сигнала/От H₂",path_to_entry,
     "Для одиночной книги показаны числа наблюдений. Последние четыре колонки — средние натуральные "
     "логарифмы отношений цен, умноженные на 10 000. Отрыв измеряется от H₂ до C₁₄. Разрыв идёт от последнего "
     "доступного закрытия до входа. Затем показаны изменения до входа от C₁₄ и от H₂. Они предшествуют покупке."),
    ("Совпадение максимумов","Часть/Правило/Ключи/Даты/Бумаги/Равны/Без диапазона 1/Без диапазона 2/Оба/Только без диапазона",exact_high,
     "Охват считается до исполнения. Совпадение максимумов относится к паре окон. Учитывается касание барами с равными минимумом и максимумом. «Оба» требует равных максимумов и такого касания в каждом окне, последний столбец исключает касания другими барами."),
    ("Покупки контрольной книги","Центр/Контроль/Часть/Масса/Даты слева/Справа/D цены/net слева/net справа/D net/Предел net/Предел цены",prices,
     "Средние и разности в б.п. Слева выполняется условие центра. Две верхние границы относятся к независимым перестановкам."),
    ("Чувствительность отбора","Центр/Контроль/Часть/Исход/Масса/В плюсе/D/Изъятия/Плюсы/Смена/Спор/Пусто",robustness,
     "В плюсе указана масса ячеек с положительной разностью средних. D дано в б.п. Далее считаются "
     "отдельные изъятия года или бумаги. Смена — другой знак относительно полного набора, спор — "
     "расхождение трёх способов расчёта. Пустые оценки учитываются отдельно."),
    ("Отбор за весь срок","День/Контроль/Новые/Пропуски/Цена/Валовой/Экономия/net/X/K5/Условие/Предел X/Предел K5",controls,
     "Разности даны в п.п. для левой книги относительно правой. Экономия положительна при меньшей комиссии. "
     "Условные пределы — абсолютные суммы на неизменном списке. Для разных пределов допустимы разные наборы. Их совместная достижимость не доказана."),
    ("Вклад замены вечера","Ветвь/Часть/Замены/Даты/Бумаги/Вклад дня/Уход вечера/Прочий день/Цепь/Общие/Перенос/Δnet/ΔX/Условие",displaced,
     "Прямые замены требуют фактической покупки REF. Денежные вклады в п.п. отнесены по входу, "
     "перенос переводит сумму net к дате начисления. Δnet и ΔX показаны по начислениям. "
     "Для отдельного вывода о замене нужны 20 дат и 5 бумаг."),
    ("Касса и финансирование","Книга/Заявки/Входы/Без входа/Ждут/Открыто/Дефицитов/Пик/Остаток/Комиссия/Финансирование/net/X",cash,
     "Дефициты считаются по моментам подачи. Пиковая нехватка и остаток показаны в процентах исходного капитала, "
     "денежные результаты в п.п. Резерв включает комиссию 5 б.п. Сверены отнесённые суммы по публикациям "
     "и равенство стоимости капитала разности net и X. Исходные ставки по отдельным датам не проверялись."),
    ("Риск и сравнение с REF","Книга/Часть/Пересечение/Одна бумага/Оба в убытке/Оба ниже пика/Дат/ΔX/net при равной загрузке/X при равной загрузке/K5 при равной загрузке",overlap,
     "Показаны даты пересечения позиций в портфеле и на одной бумаге. Убыток относится ко всему дню. Последние три столбца — разности в п.п. при приведении обеих книг к меньшей загрузке. "
     "Сопоставление использует известный итог периода. Ранги K5 для частей независимы.")
)


def exhibits(rows):
    data={name:Index(group) for name,group in rows.items()}
    text=["# С6‑07. Денежные сравнения и охват","",
          "Прочерк означает отсутствие оценки. R включает R1 и R2.",""]
    for title,columns,emit,note in EXHIBITS:
        text.extend(["## "+title,"",note,"",*table(columns,emit(data)),""])
    return "\n".join(text).encode()
