"""Read-only browser of published D/H/T summaries. No raw inputs or financial reducers."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import re
from revision_market_verify import IDS, STATE, nested, read, require, sha, unique

SOURCE = STATE/'revision_market_slices_01'
DEST = Path(__file__).with_suffix('.html')
PAPERS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
DAY = 't year quarter ym month part stage regime vol liq'.split()
HOUR = 'h part part_h'.split()
TRADES = 'sign route overnight censor width t part year regime vol liq clock'.split()
D_FIELDS = 'n active dates pos neg zero positive negative net fee gn gi b dv u'.split()
EXTRA = 'exp rf xs buy sell present carry wins_active'.split()
T_FIELDS = 'n net gross fee xs K removed lost open'.split()
PATHS = 'net minutes bars lo hi lc hc one three six evening first'.split()


def unpack(folder, pin):
    require(re.fullmatch('[a-f0-9]{64}',pin),'journal pin')
    lines = read(folder/'journal.jsonl',pin).splitlines()
    log = [json.loads(row.decode('utf-8'),object_pairs_hook=unique) for row in lines]
    require([r['status'] for r in log]==['START','SAVED','SAVED','SUCCESS'],'nonterminal')
    require(all(row['comparison']==log[0]['comparison'] for row in log) and
            re.fullmatch('[a-f0-9]{64}',log[0]['comparison']),'comparison pin')
    values = []
    for i,role in enumerate(['author','independent'],1):
        rec = log[i]
        require(rec['role']==role and re.fullmatch('[a-f0-9]{64}',rec['sha256']),'role')
        payload = read(folder/(role+'.json.gz'),rec['sha256'])
        require(len(payload)==rec['bytes'],'length')
        values.append(json.loads(gzip.decompress(payload).decode('utf-8'),object_pairs_hook=unique))
    require(nested(*values)==log[-1]['max_delta'],'delta')
    return values[0]


def numbers(v):
    require(all(type(x) in (float,int) and math.isfinite(x) for x in v),'numeric fields')
    return v


def dist(group, n):
    require(type(group) is list and len(group)==5,'distribution')
    k = group[0]
    require(type(k) is int and 0<=k<=n,'sample')
    if not k:
        require(group[1:]==[None]*4,'empty distribution')
    else:
        numbers(group[1:])
    return group


def select(item, section, label):
    if section=='T':
        fields = numbers([item[k] for k in T_FIELDS])
        require(set(item['stats'])==set(PATHS),'trade path')
        return fields+[[dist(item['stats'][key],item['n']) for key in PATHS]]
    keys = D_FIELDS+EXTRA if section=='D' else D_FIELDS
    out = numbers([item[k] for k in keys])
    if label=='t':
        v = item['day_fraction']
        if v is not None:
            numbers([v])
        out.append(v)
    return out


def project(data):
    require(set(data)=={str(i) for i in range(len(IDS))},'book coverage')
    output = {}
    for i,name in enumerate(IDS):
        book = data[str(i)]
        require(set(book)==set('DHFTJ') and set(book['D']['t'])==set(PAPERS),'inventory')
        item = output[name] = {}
        for sec,labels in [('D',DAY),('H',HOUR),('T',TRADES)]:
            source = book[sec]
            values = item[sec] = dict(all={'R':select(source['all'],sec,'all')})
            for label in labels:
                group = source[label]
                require(all(re.fullmatch('[A-Za-z0-9:+/_-]+',k) for k in group),'group key')
                values[label] = {k:select(record,sec,label) for k,record in sorted(group.items())}
        for field in ('quarter','year'):
            source = book['D']['net_t_'+field]
            periods = list(item['D'][field])
            require(set(source)=={t+'/'+p for t in PAPERS for p in periods},'ticker periods')
            item['D']['matrix_'+field] = {
                t:numbers([source[t+'/'+p] for p in periods]) for t in PAPERS}
    return output


PAGE = r'''<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Двенадцать книг · S5 и S6</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1450px;padding:2vw;background:#f3f5f4;color:#172f39;font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,nav,footer{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1,h2,p{margin:0 0 .65rem}h1{font-size:clamp(23px,3vw,36px);letter-spacing:-.04em}h2{font-size:18px}
nav{justify-content:start;padding:9px 0 16px}label{display:grid;font-size:13px;gap:4px}select{font:15px system-ui;color:inherit;background:white;padding:9px;border:1px solid #bdcdcf;border-radius:6px}
article{background:white;border-radius:12px;padding:18px;border:1px solid #dfe6e4}
.wrap{overflow:auto;max-height:62vh;border:1px solid #e4e9e9;border-radius:8px}table{border-collapse:separate;border-spacing:0;font-size:14px;min-width:100%}
th,td{text-align:right;border-bottom:1px solid #edf1f0;padding:7px 12px;white-space:nowrap}
thead th{position:sticky;top:0;background:#e8f0ef;z-index:2;font-weight:600}
tbody th,thead th:first-child{position:sticky;left:0;text-align:left;background:#edf3f3;z-index:1}
thead th:first-child{z-index:3;background:#d9e7e5}tbody tr:hover td{background:#f7f8e9}
b,.pos{color:#006958}.neg{color:#9e3e1a}.na,small,.note{font-size:13px;color:#49616d}
a{color:#165c79}footer{margin-top:16px;justify-content:start}aside{background:#e8f0ef;padding:12px 16px;border-radius:8px;margin:12px 0}
summary{cursor:pointer}code{overflow-wrap:anywhere}#hint{max-width:1080px}
@media(max-width:680px){article{padding:10px}body{padding:12px}th,td{font-size:12px;padding:6px}label{max-width:100%}}
</style>
<body><header><div><b>РАЗРАБОТКА · 2015–30.12.2021</b><h1>Из чего складывается результат</h1></div>
<strong>12 книг · Только R · V и OOS закрыты</strong></header>
<nav>
<label>Книга<select id="book"></select></label>
<label>Раздел<select id="view"><option value="D">Дневные вклады</option><option value="H">Торговые сессии</option><option value="T">Сделки</option><option value="P">Путь сделки</option></select></label>
<label>Срез<select id="slice"></select></label>
<label id="groupBox">Группа<select id="group"></select></label>
</nav>
<article><h2 id="heading"></h2><p id="hint"></p>
<div class="wrap" tabindex="0" id="table"></div>
<aside id="legend"></aside>
<small>Денежные вклады показаны в исходных долях до деления на 17. Для вклада портфеля в п.п. множитель 100/17. Суммы начислений и отметки пути не являются годовыми процентами. Значения округлены только для показа. Наведите на число для полной точности. NA означает отсутствие наблюдения.</small></article>
<footer><a href="revision_explorer.html">Граница Парето</a><a href="../kartochki/REVISION_MARKET_A.md">Правила панели</a><a href="revision_stats_report.md">Статистические ограничения</a></footer>
<p class="note">Разведочные срезы по известным результатам. Сравнение двух реализаций не даёт независимой рыночной выборки. R1 охватывает 2015–2018, R2 — 2019–2021. Состав срезов зависит от наличия наблюдений.</p>
<details><summary>Проверка происхождения</summary>SHA256 журнала двух сверенных публикаций <code>__PIN__</code></details>
<script>
'use strict';
const data=__DATA__, el=k=>document.getElementById(k);
const labels={all:'Весь период',t:'Бумага',year:'Год',quarter:'Квартал',month:'Месяц года',ym:'Год и месяц',part:'Часть R',stage:'Этап позиции',regime:'Режим рынка',vol:'Волатильность',liq:'Ликвидность',h:'Время МСК',part_h:'Часть R и время',sign:'Знак результата',route:'Тип сигнала',overnight:'Переносы',censor:'Статус выхода',width:'Ширина портфеля',clock:'Время входа',matrix_year:'Бумага × год',matrix_quarter:'Бумага × квартал'};
const terms={flat:'Без позиции',buy:'Покупка',sell:'Продажа',middle:'Удержание',both:'Вход и выход',positive:'Плюс',negative:'Минус',zero:'Ноль',closed:'Закрыта',open:'Открыта',day:'Дневной',night:'Вечерний'};
const hours=['До 11:00','11:00–14:00','14:00–18:00','С 18:00'];
const pathNames=['Итог net','Минуты до продажи','Баров в позиции','MAE · минимум','MFE · максимум','Мин. по закрытиям','Макс. по закрытиям','1-е закрытие','3-е закрытие','6-е закрытие','К вечеру входа','После переноса'];
const monetary=['Строк','Активных','Активных дат','Плюсов','Минусов','Нулей','Сумма плюсов','Сумма минусов','net','Комиссия','Ночной гэп','Гэп внутри дня','Тело бара','Дивиденды','Оборот'];
const extra=['Экспозиция','Ставка','Сверх ставки','Покупки','Продажи','С барами','Переносы','Активных в плюс'];
const context={regime:'Знак медианы изменения цены за 20 дат среди доступных бумаг, минимум девять.',vol:'Знак отклонения RMS доходностей за 20 дат от собственной исторической медианы.',liq:'Знак отклонения медианы оборота за 20 дат от собственной исторической медианы. Это приближение, не глубина рынка.'};
function options(id,values,names,def){
 const field=el(id), prior=field.value;
 field.innerHTML=values.map(k=>'<option value="'+k+'">'+names(k)+'</option>').join('');
 field.value=values.includes(prior)?prior:(def||values[0]||'');
}
function selected(){return data[el('book').value][el('view').value==='P'?'T':el('view').value]}
function title(k){
 const f=el('slice').value;
 if(f==='h')return hours[k];
 if(f==='part_h'){const [r,h]=k.split('/');return r+' · '+hours[h]}
 if(context[f])return ({'-1':'−1 · ниже','0':'0 · равно','1':'+1 · выше','NA':'NA'})[k]||k;
 return terms[k]||k;
}
function reset(){
 const all=selected(),view=el('view').value;
 options('slice',Object.keys(all),k=>labels[k],({D:'t',H:'h',T:'sign',P:'all'})[view]);
 refresh();
}
function refresh(){
 const path=el('view').value==='P',group=selected()[el('slice').value];
 el('groupBox').style.display=path?'grid':'none';
 options('group',Object.keys(group).sort(),title);draw();
}
function cell(v){
 if(v===null)return '<td class="na">NA</td>';
 const s=Number.isInteger(v)?String(v):Math.abs(v)<0.000001?v.toExponential(3):v.toFixed(6);
 return '<td title="'+v+'">'+s.replace('.',',').replace('-','−')+'</td>';
}
function draw(){
 const view=el('view').value,f=el('slice').value,all=selected(),group=all[f],names=Object.keys(group).sort();
 let headers=[],rows=[],hint=context[f]||'',legend='';
 if(!names.length){
   el('table').textContent='NA · Нет наблюдений';el('legend').textContent='';el('hint').textContent=hint;
   el('heading').textContent=el('book').value+' · '+labels[f];return;
 }
 if(view==='P'){
   const k=el('group').value,r=group[k];
   headers=['Отметка','Наблюдений','Среднее','10%','Медиана','90%'];
   rows=r[9].map((v,i)=>[pathNames[i],...v]);
   hint+=' Сделок в группе — '+r[0]+'. Для каждой отметки свой знаменатель. Распределения по верхнему рангу.';
   legend='Минимум и максимум включают ноль и внутрибарные оценки по high и low. Порядок экстремумов неизвестен. Продажа по экстремуму не предполагается. Вечер относится только к сохранённым позициям. После переноса показано первое следующее открытие до комиссии.';
 }else if(view==='T'){
   headers=[labels[f],'Сделок','net','До комиссии','Комиссия','Сверх ставки','Без лучших 5%','Снято','Потеряли плюс','Открытых'];
   rows=names.map(k=>[title(k),...group[k].slice(0,9)]);
   hint+=' Срез по входу в сделку. Для распределений переключитесь на «Путь сделки».';
   legend='Список лучших 5% определён по всей книге. «Потеряли плюс» означает положительный итог до комиссии при неположительном net. Ширина — число бумаг в портфеле сразу после исполнения.';
 }else if(f.startsWith('matrix_')){
   headers=['Бумага',...Object.keys(all[f.slice(7)]).sort()];
   rows=names.map(k=>[title(k),...group[k]]);
   hint='Сумма net на каждой бумаге в отдельном календарном периоде.';
   legend='Каждая ячейка относится к дате начисления. Это представление не учитывает перераспределение свободного капитала.';
 }else{
   headers=[labels[f],...monetary];
   if(view==='D')headers.push(...extra);
   if(f==='t')headers.push('Доля побед');
   rows=names.map(k=>[title(k),...group[k]]);
   if(view==='D'){
     hint+=' Каждая строка наблюдения — бумага за финансовую дату. Для просмотра всех полей прокрутите таблицу вправо.';
     legend='Активная дата бумаги имеет положительную экспозицию. Доля побед дана в долях единицы по активным дням бумаги. Ночной гэп исключает дивиденд. Ставка относится к занятой экспозиции.';
   }else{
     hint='Время начала бара в Москве. Левая граница включена. Единица наблюдения — активная бумага, дата и сессия.';
     legend='Отсутствующие сессии без позиции не включены. Начисление ставки по часам не определено. Дивиденды отдельно от гэпа.';
   }
 }
 el('heading').textContent=el('book').value+' · '+labels[f];
 el('hint').textContent=hint;el('legend').textContent=legend;
 el('table').innerHTML='<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr><th>'+r[0]+'</th>'+r.slice(1).map(cell).join('')+'</tr>').join('')+'</tbody></table>';
 el('table').scrollTop=0;el('table').scrollLeft=0;
}
options('book',Object.keys(data),k=>k);
el('view').onchange=el('book').onchange=reset;
el('slice').onchange=refresh;el('group').onchange=draw;reset();
</script></body></html>'''


def render(folder,pin):
    panel = project(unpack(folder,pin))
    data = json.dumps(panel,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return PAGE.replace('__PIN__',pin).replace('__DATA__',data.replace('<',r'\u003c')).encode()


def save(folder,pin,destination):
    body = render(folder,pin)
    with destination.open('xb') as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
    require(sha(read(destination))==sha(body),'output SHA')
    return len(body),sha(body)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal-sha256',required=True)
    arg = parser.parse_args()
    print(save(SOURCE,arg.journal_sha256,DEST))
