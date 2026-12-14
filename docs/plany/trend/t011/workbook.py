"""Portable, filterable drill-down over the existing T-011 results."""
from pathlib import Path
import csv
import json
from openpyxl import Workbook,load_workbook
from openpyxl.styles import PatternFill,Font,Alignment
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import CellIsRule

d=Path(__file__).resolve().parent
book=Workbook()
book.remove(book.active)
book.properties.title='S3 и S4 · допуск 51–59'
book.properties.creator='Исследование Т-011'
rows=list(csv.DictReader((d/'attempts.csv').open()))
names=[
'Дни в тройке','Продление права','Верхняя тень',
'Ширина спроса','Резерв третьего места','Резервный лидер',
'Выход после объёма','Потеря минимума','Возврат после убытка',
'Утренний разрыв','Разворот первого часа','Аванс на закрытии',
'Доля объёма роста','Цена накопления','Навес предложения',
'Пробой вчерашнего дня','Возврат в диапазон','Догоняющий лидер',
'Общий убыток','Защита при падении','Отставание от рынка',
'Без лучшего дня','Частота опережения','Дневное подтверждение',
'Пауза в тренде','Наращивание','Повторный вход']
for r,name in zip(rows,names):
    r['name']=name
    r['id']=str(r['id'])
    r['status']='Отказ'
    r['half']='Да' if float(r['H1'])>0 and float(r['H2'])>0 else 'Нет'
    r['duplicate']='Да' if r['same_U6']=='True' else 'Нет'
    r['coverage']='Нет' if 'coverage' in r['fail'] else 'Да'


def fill(s):
    return PatternFill('solid',fgColor=s)


def tab(title,subtitle,labels,data,widths,fmt='0.000',sign=()):
    ws=book.create_sheet(title)
    ws.sheet_view.showGridLines=False
    ws.freeze_panes='B5'
    ws.sheet_properties.pageSetUpPr.fitToPage=True
    ws.sheet_properties.tabColor='157975'
    ws.page_setup.fitToWidth=1
    ws.page_setup.fitToHeight=1
    last=get_column_letter(len(labels))
    for ix,text in enumerate([title,subtitle],1):
        ws.merge_cells(f'A{ix}:{last}{ix}')
        c=ws.cell(ix,1,text)
        c.fill=fill('103552' if ix==1 else 'DCECF0')
        c.font=Font(name='Calibri',size=15 if ix==1 else 11,bold=ix==1,color='FFFFFF' if ix==1 else '103552')
        c.alignment=Alignment(vertical='center',indent=1,wrap_text=True)
        ws.row_dimensions[ix].height=30 if ix==1 else 40
    ws.row_dimensions[3].height=5
    ws.row_dimensions[4].height=34
    for j,(label,width) in enumerate(zip(labels,widths),1):
        ws.column_dimensions[get_column_letter(j)].width=width
        c=ws.cell(4,j,label)
        c.fill=fill('157975')
        c.font=Font(bold=True,color='FFFFFF')
        c.alignment=Alignment(horizontal='center',vertical='center',wrap_text=True)
    for i,rec in enumerate(data,5):
        ws.row_dimensions[i].height=21
        for j,value in enumerate(rec,1):
            if type(value)==str:
                try:value=float(value)
                except ValueError:pass
            c=ws.cell(i,j,value)
            c.fill=fill('F0F6F9' if i%2 else 'FFFFFF')
            c.font=Font(name='Calibri',size=11,color='143851',bold=j==1)
            if isinstance(value,(int,float)):c.number_format=fmt
            if value in ('Недобор','Отказ'):c.font=Font(color='9D3419',bold=True)
    for j in sign:
        col=get_column_letter(j)
        for test,color in [('lessThan','FFE4D9'),('greaterThan','D7F2E7')]:
            ws.conditional_formatting.add(f'{col}5:{col}{4+len(data)}',CellIsRule(operator=test,formula=['0'],fill=fill(color)))
    ws.auto_filter.ref=f'A4:{last}{4+len(data)}'
    ws.print_title_rows='1:4'
    return ws


g=json.loads((d/'peer/control131.json').read_text())['goals']['rows']
tab('Цели · 15 из 16','Контроль 131. Оба окна зависимы. Новых финалистов нет. Запас меньше нуля означает недобор.',
    ['Окно','Стратегия','Показатель','Цель','131','Запас','Статус'],
    [['До 03.02.26' if x['period']=='MAIN' else '2022–25',x['strategy'],
      dict(sharpe='Шарп',ret='Доходность, %',dd='Просадка |%|',wr='Дней плюс, %')[x['metric']],
      abs(x['target']),abs(x['value']),x['margin'],'Да' if x['passed'] else 'Недобор'] for x in g],
    [17,15,20,13,13,13,14],fmt='0.0000',sign=[6])


def grid(title,descr,cols,labels,sign=()):
    data=[[r[c] if r[c] else '−∞' for c in cols.split()] for r in rows]
    return tab(title,descr,labels.split('|'),data,[10]+[27 if k=='name' else 14 for k in cols.split()[1:]],sign=sign)


grid('Варианты','2015–2021. Рост в обеих половинах у четырёх правил. Ни одно не прошло всю проверку.',
     'id name annual_pct delta_pp H1 H2 half status','Код|Механизм|Год, %|Δ год, п. п.|Δ 15–18|Δ 19–21|Обе > 0|Допуск',[4,5,6])
grid('Фильтры','Нужно 12 месяцев и 3 бумаги в каждой половине. Q3 строго выше нуля. −∞ означает пустую половину в нижнем хвосте.',
     'id months1 months2 coverage Q3 min_leave_year duplicate','Код|Мес. 1|Мес. 2|Покрытие|Q3, п. п.|Δ мин. без года|Дубль У6',[5,6])
grid('Риски','Разработка. Просадки по бумагам и по сумме дневных результатов портфеля приведены отдельно.',
     'id sharpe dd wr exposure_pct portfolio_dd joint_loss rho_S4','Код|Шарп|Прос. бумаг %|Дни плюс %|Капитал %|Прос. S3 %|Убытки с S4|Связь с S4')
grid('Устойчивость','Прирост к исходной S3 в п. п. за год. Для сопоставления экспозиции контроль масштабирован по среднему капиталу.',
     'id delta_pp no_top no_div double_fee lag_in lag_out equal_exposure_pp_year','Код|Исходный|Без 5%|Без выплат|Плата ×2|Лаг входа|Лаг выхода|Равная доля',list(range(2,9)))
grid('Неопределённость','Разработка. Интервал 95% по 2000 совместным блочным повторам длиной 20 сессий. Разности в п. п. в год.',
     'id name left95 right95 min_leave_stock next_pp','Код|Механизм|Низ 95%|Верх 95%|Мин. без бумаги|Оба лага',[3,4,5,6])
p=d/'S3_S4_T011.xlsx'
book.save(p)
copy=load_workbook(p)
assert [s.max_row for s in copy]==[20]+[31]*5
assert all(s.auto_filter.ref for s in copy)
print('PASS',len(copy.sheetnames),'sheets')
