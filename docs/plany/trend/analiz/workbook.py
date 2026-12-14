"""Presentation of existing results only. Run after restoring the evidence bundle."""
import csv
import datetime
from pathlib import Path
import xlsxwriter
from openpyxl import load_workbook

base = Path(__file__).resolve().parent
def read(name, folder="evidence"):
    with (base / folder / (name + ".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

file = base/"S3_S4.xlsx"
book = xlsxwriter.Workbook(file, {"strings_to_formulas": False, "strings_to_urls": False})
book.set_properties({"created":datetime.datetime(2026,12,14)})
def style(**props):
    return book.add_format({"font_name": "Calibri", "font_size": 11, **props})
navy, teal = "#16334B", "#00665E"
title = style(font_color="white", bg_color=navy, bold=True, font_size=16, valign="vcenter")
label = style(font_color=navy, bg_color="#E5F4F2", valign="vcenter", text_wrap=True)
header = style(font_color="white", bg_color=teal, bold=True, text_wrap=True, valign="vcenter")
fmts = {(n, kind):style(bg_color=("#FFFFFF", "#F0F5F8")[n], font_color=navy,
                       num_format={"i":"0","n":"0.0000","p":"0.00%","t":"General"}[kind])
        for n in (0,1) for kind in "inpt"}
bad = style(bg_color="#FFE6D9", font_color="#8A361A")
good = style(bg_color="#D7F2DE", font_color="#165C38")
tr = {"True":"да","False":"нет","MAIN":"Отбор","TRAIN":"Разработка",
      "MAIN_ex2023":"Без 2023","positive":"Рост","nonpositive":"Нет роста",
      "UNKNOWN":"Нет данных","sharpe":"Шарп","return":"Доходность",
      "wr_mean17":"Дни +","dd":"Просадка","calendar_original_WR":"Календарь",
      "legacy252_original_WR":"252 сессии"}
index = book.add_worksheet("Обзор")
index.hide_gridlines(2)
index.set_column(0,0,26)
index.set_column(1,1,86)
index.set_row(0,37)
index.merge_range("A1:B1","S3 и S4    /    Разбор 50 кругов    ·    Т-010",title)
index.set_row(1,54)
index.merge_range("A2:B2","Оценка 131   •   8 из 8 целей на 03.01.2022–03.02.2026   •   7 из 8 на 2022–2025.   В таблицах показан период отбора. Отложенная выборка закрыта. Нажмите на название листа для перехода.",label)
counts = {}
def sheet(name, note, rows, fields):
    specs = [v.split("|") for v in fields.split(";")]
    ws = book.add_worksheet(name)
    ws.hide_gridlines(2)
    ws.set_tab_color(teal)
    ws.freeze_panes(3,2)
    ws.set_row(0,32)
    ws.set_row(1,36)
    ws.set_row(2,34)
    ws.merge_range(0,0,0,len(specs)-1,name+"    /    "+str(len(rows))+" строк",title)
    ws.merge_range(1,0,1,len(specs)-1,note,label)
    for j,(k,h,width,kind) in enumerate(specs):
        if k in "opening round num train_num rows S3 S4 admitted_true opened_exact_names common added common_gain common_loss days own_held_sessions".split():
            kind="i"
        ws.set_column(j,j,int(width))
        ws.write(2,j,h,header)
        if k in ("met","admitted","reconstructed_admitted"):
            for value,color in (("да",good),("нет",bad)):
                ws.conditional_format(3,j,len(rows)+2,j,{"type":"cell","criteria":"==","value":'"'+value+'"',"format":color})
        for i,row in enumerate(rows,3):
            val=row[k]
            if val and kind!="t":
                val=float(val)
            elif val:
                val=tr.get(val,val)
            ws.write(i,j,val,fmts[i%2,kind])
    ws.autofilter(2,0,len(rows)+2,len(specs)-1)
    n=3+len(counts)
    index.set_row(n,43)
    index.write_url(n,0,"internal:'"+name+"'!A1",string=name)
    index.write(n,1,note,label)
    counts[name]=len(rows)
sheet("Цели","Все открытия. Выберите основание «Календарь» и № 131 для основной пары. Дефицит дан в единицах цели. Доходность, просадка и дни в процентах.",
      [r for r in read("opening_goal_gaps","inputs") if r["period"]=="2022_2026"],
      "opening|№|9|n;strat|Стратегия|13|t;basis|Основание|17|t;metric|Цель|18|t;target|Порог|12|n;value|Факт|12|n;deficit|Дефицит|13|n;met|Выполнена|15|t")
sheet("Круги","Варианты разработки по кругу появления. Допуск означает прохождение базовых условий. Открытия по имени включают последующее использование.",
      read("rounds"),"round|Круг|12|n;rows|Вариантов|14|n;S3|S3|12|n;S4|S4|12|n;admitted_true|Допущено|15|n;opened_exact_names|Открыто по имени|22|n")
sheet("Допуск","Разработка. Условия применены к исходным строкам. Столбец причин содержит все нарушения базовых условий. Для дополнительных решений см. карту в отчёте.",
      read("gates_all","inputs"),"num|Номер|11|n;round|Круг|10|n;strat|Стратегия|14|t;reconstructed_admitted|Допуск|12|t;close|Шарп|10|n;half1|2015–18|11|n;half2|2019–21|11|n;next|След. бар|12|n;base_reject_reasons|Нарушения|40|t;name|Вариант|78|t")
sheet("Перенос","Имена могут повторяться. Пустое поле указывает на отсутствие точного соответствия. Изменение Шарпа дано от разработки к отбору.",
      read("transfers"),"opening|№|10|n;strat|Стратегия|13|t;train_num|Строка|12|n;train_sharpe|Разработка|15|n;MAIN_sharpe|Отбор|12|n;sharpe_change|Изменение|14|n;name|Вариант|75|t")
sheet("Бумаги","Вклад в накопленный результат до процентов на остаток. Экспозиция показана в среднем. Отбор и разработку фильтруйте отдельно.",
      read("stock_attribution"),"period|Период|16|t;strategy|Стратегия|14|t;ticker|Бумага|11|t;gross_pp|До затрат, п. п.|15|n;fees_pp|Комиссии, п. п.|14|n;net_pp|Вклад, п. п.|14|n;mean_exposure|Экспозиция|16|p")
sheet("Режимы","Изменение IMOEX за 20 завершённых сессий накануне. Деление на сумму экспозиций даёт отдачу на единицу занятого капитала за сессию.",
      read("IMOEX_exposure_NORMALIZED"),"scope|Период|16|t;strategy|Стратегия|14|t;IMOEX_regime|Индекс|16|t;days|Сессии|12|n;net_pp|Вклад, п. п.|15|n;exposure_sum|Сумма экспозиций|16|n;net_per_unit_exposure|Отдача|14|p")
sheet("Доля S4","Оценка 128 → 131. Влияние знака при прежнем знаменателе, затем добавление дней. По бумаге, до усреднения по 17.",
      read("wr128_131_by_ticker"),"ticker|Бумага|12|t;common|Общие|12|n;added|Новые|11|n;common_gain|В плюс|11|n;common_loss|Из плюса|12|n;old_WR_primary|128, %|11|n;new_WR_primary|131, %|11|n;common_sign_primary|Знак, п. п.|14|n;add_population_primary|Состав, п. п.|15|n")
for s,k in (("S3","S3h"),("S4","S4_131")):
    sheet("Сделки "+s,"Модельные сделки субсчетов. Для рейтинга лучших 5% фильтруйте «Полная» = «да». Все денежные вклады уже взвешены. Даты относятся к сигналу.",
          read(k+"_RANKED_EPISODES"),"ticker|Бумага|11|t;book|Субсчёт|12|t;closed_roundtrip_in_window|Полная|12|t;entry_native_event_day|Вход|15|t;exit_native_event_day|Выход|15|t;own_held_sessions|Сессии|11|n;net_close_pp|Итог, п. п.|13|n;overnight_gap_close_pp|Между сессиями|15|n;div_close_pp|Выплаты|12|n;fee_pp|Комиссия|12|n")
book.close()
wb=load_workbook(file,read_only=True)
for name,n in counts.items():
    assert wb[name].max_row==n+3, name
print(counts)
