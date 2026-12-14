"""Offline R explorer. No model, Pareto, test statistic or score is computed here."""
import json
from pathlib import Path
from revision_joint_verify import check
from revision_stats_verify import verified

LABELS = {
    'VOLUME':'Объём', 'FLOW':'Поток', 'HOLD':'Удержание', 'ENTRY':'Вход',
    'EXIT':'Выход', 'CONTINUE':'Продолжение', 'MIX':'Сочетание', 'RETURN':'Доход',
    'UNKNOWN':'Класс не установлен', 'FIRST':'Первое событие', 'CONFIRM':'Подтверждение',
    'TRANSFER':'Перенос', 'VOTE':'Голосование', 'POST':'После пробоя',
    'SPEED':'Темп', 'ORDER':'Порядок цен', 'SIDES':'Две стороны', 'EVENING':'Вечер',
    'LARGE':'Крупные события', 'SIZE':'Размер позиции', 'EARLY':'Ранний вход',
    'REPLACE':'Замена', 'PRENIGHT':'До переноса', 'ABSORB':'Поглощение',
    'GAP_RECLAIM':'Возврат после гэпа','OPENFLOW':'Поток открытия',
    'TWO_CLOSE':'Два закрытия','DOWN_RECLAIM':'Возврат после снижения',
    'GROUP_BOUNCE':'Групповой отскок','LOSS':'Память убытка','PAIR':'Пара','WAIT':'Ожидание'}
TICKERS = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
GATES = ['sharpe','years','measure','drawdown','without_best5']
WINDOWS = {'unit':102,'c103':103,'full':128}


def stats(panel, key):
    r = panel['rows'][key]
    return dict(half=r['halves'], Y=r['Y']['flip'], P=[TICKERS[i] for i in r['P']['flip']],
                net=r['Y']['total'], signP=r['P']['total']>0,
                grids=[[panel['grids'][b]['rows'][key][k] for k in ('n','nmax','holm')]
                       for b in ('B7','B4')])


def projection():
    p, m = check()
    s = verified()
    if s['m'] != 156 or s['differences'] != dict(sign=[],q=[],grids={
            b:dict(rows=[],winners=[]) for b in ('B4','B7')}):
        raise ValueError('statistics need separate panels')
    result = {}
    for key, rec in sorted(m['centres'].items()):
        v, gap, mask, extra = p['rows'][key]
        metric, _, margins, flags = extra[:4]
        n, family = int(key[1:4]),key[5:7]
        window = 'unit' if n<=102 else 'c103' if n==103 else 'full'
        group = window+'/'+family
        valid = n!=109 and metric['ekspoziciya_pct']>0
        front = p['sets'][f'{group}/all/{WINDOWS[window]}'][2]
        if (key in s['A']['rows']) != (n!=109) or (key in front and not valid):
            raise ValueError(key)
        result[key] = dict(group=group,valid=valid,front=key in front,
            label=LABELS[rec['class']],source=rec['source'],scope=rec['scope'],
            tech=rec['technical'],later=rec['later'],economic=rec['economic'],
            v=v,gap=gap,mask=mask,gates=[[flags[f],margins[f]] for f in GATES],
            stress=stats(s['A'],key) if n!=109 else None)
    for window, last in WINDOWS.items():
        for family in ('S5','S6'):
            group = window+'/'+family
            chosen = [key for key,v in result.items() if v['group']==group and v['valid']]
            size,_,front = p['sets'][f'{group}/all/{last}'][:3]
            if len(chosen)!=size or not set(front)<=set(chosen):
                raise ValueError(group)
    if len(result)!=141 or sum(v['stress'] is not None for v in result.values())!=135:
        raise ValueError('coverage')
    return result


PAGE = r'''<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>S5 и S6 · Ретроспектива R</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1390px;padding:2.4vw;background:#f3f5f4;color:#172f39;font:15px/1.45 system-ui,sans-serif;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0 0 .65rem}h1{font-size:clamp(23px,3vw,37px);letter-spacing:-.04em}h2{font-size:18px}
header,nav,.legend{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
a{color:#165c79}nav{justify-content:start;padding:9px 0 16px}select,button{padding:9px;color:inherit;font:inherit;background:white;border:1px solid #bdcdcf;border-radius:6px;max-width:100%}
label{display:grid;font-size:13px;gap:3px}select{font-size:15px}main{display:grid;grid-template-columns:1.55fr 1fr;gap:14px}
article,aside{border-radius:14px;background:white;padding:18px;min-width:0;border:1px solid #dfe6e4}
small,.note{font-size:13px;color:#415866}b,.ok{color:#006958}.bad{color:#9e3e1a}strong{font-weight:680}
svg{display:block;width:100%;margin:12px 0}svg text{font:14px system-ui;fill:#415866}
circle[data-id]{cursor:pointer}circle[data-id]:focus{stroke:#172f39;stroke-width:3}
table{width:100%;border-collapse:collapse;font-size:14px;margin:6px 0 13px}th,td{text-align:right;border-bottom:1px solid #edf1f0;padding:4px 2px}
th:first-child,td:first-child{text-align:left}th{font-size:12px;color:#526773;font-weight:600}
footer{padding:16px 0}footer a{margin-right:16px}.legend{font-size:13px;justify-content:start}
#card{font-size:14px}#chartNote{padding:10px;background:#eff6f4;border-radius:5px}
@media(max-width:950px){main{grid-template-columns:1fr}body{padding:12px}article,aside{padding:12px}th,td{font-size:12px}}
</style>
<body><header><div><b>РАЗРАБОТКА · 2015–30.12.2021</b>
<h1>Четыре цели S5 и S6</h1></div><strong>141 центр · V и OOS закрыты</strong></header>
<p>Выберите рамку и центр. Точки показывают две из четырёх осей. Чем правее и выше, тем лучше.</p>
<nav>
<label>Рамка<select id="window"><option value="full">C104–128 · полная</option><option value="unit">C100–102 · STANDARD</option><option value="c103">C103 · отдельно</option></select></label>
<label>Стратегия<select id="family"><option>S5</option><option>S6</option></select></label>
<label>Горизонталь<select id="x"></select></label>
<label>Вертикаль<select id="y"></select></label>
<label>Центр<select id="centre"></select></label>
</nav>
<main><article><h2 id="summary"></h2>
<div class="legend"><b>◆ Парето по 4 целям</b><span>● Остальные</span><strong class="bad">◎ Выбран</strong><span>┄ Цель</span></div>
<svg viewBox="0 0 660 435" id="plot" role="group" aria-label="Проекция сравнимых центров"></svg>
<p id="chartNote"></p>
<p class="note">Граница рассчитана сразу по четырём целям, включая скрытые оси. Точка на ней может уступать другой в этой проекции. Срез включает все сопоставимые центры выбранной рамки и стратегии, независимо от первичных отказов. Соседи и контроли сюда не входят.</p>
<p class="note">Одинаковые координаты могут перекрываться. Через список доступны все центры рамки, включая C109 с техническим отказом и книги с нулевой экспозицией. Эти исключения не нанесены на график.</p>
</article><aside id="card" aria-live="polite"></aside></main>
<footer><p>Разведочный анализ на многократно использованном R. Подтверждения на независимой рыночной выборке нет. Проверки реализации не увеличивают число рыночных наблюдений.</p>
<a href="revision_pareto_report.md">Парето</a><a href="revision_stats_report.md">Устойчивость</a><a href="revision_map_report.md">Карта</a><a href="../kartochki/REVISION_STATS.md">Методика</a></footer>
<script>
'use strict';
const data=__DATA__, el=id=>document.getElementById(id);
const titles=['Sharpe EW','Доход за год, %','Просадка, п.п.','Прибыльные дни, %'];
const goals={S5:[1.28,1.8,-1.9,57.8],S6:[2.06,3.7,-4.7,61.4]};
const gate=['Sharpe ≥ 1,5','Все годы > 0','Мера ≤ контроля','Просадка ≥ контроля','Без лучших 5%'];
const status={FAIL:'отказ',BLOCKED:'закрыто',INCONCLUSIVE:'недостаточно наблюдений',UNKNOWN:'нет статуса',CORRELATION:'отказ по корреляции',NEIGHBOUR:'отказ по соседям',REJECTED:'отказ'};
const fmt=n=>n.toFixed(3).replace('.',',').replace('-','−');
const opts=arr=>arr.map((t,i)=>'<option value="'+i+'">'+t+'</option>').join('');
const chosen=()=>Object.keys(data).filter(k=>data[k].group===el('window').value+'/'+el('family').value);
function reset(){
 const ids=chosen();
 el('centre').innerHTML=ids.map(k=>'<option>'+k+'</option>').join('');
 el('centre').value=ids.includes('C128:S5-1')?'C128:S5-1':ids[0];draw();
}
function select(k){el('centre').value=k;draw()}
function draw(){
 const key=el('centre').value, r=data[key], target=goals[el('family').value];
 const x=+el('x').value,y=+el('y').value,ids=chosen().filter(k=>data[k].valid);
 const scale=(i,a,b)=>{
   const nums=[target[i],...ids.map(k=>data[k].v[i])];
   const lo=Math.min(...nums),span=Math.max(...nums)-lo||1;
   return {at:v=>a+(b-a)*(v-lo)/span,ticks:Array.from({length:5},(_,j)=>lo+span*j/4)};
 };
 const X=scale(x,95,625),Y=scale(y,365,45);
 let out='<text x="12" y="17">'+titles[y]+'</text><text x="360" y="426" text-anchor="middle">'+titles[x]+'</text>';
 for(const v of X.ticks)out+='<path stroke="#e4ebed" d="M'+X.at(v)+' 30V377"/><text text-anchor="middle" x="'+X.at(v)+'" y="398">'+fmt(v)+'</text>';
 for(const v of Y.ticks)out+='<path stroke="#e4ebed" d="M80 '+Y.at(v)+'H640"/><text text-anchor="end" x="72" y="'+(Y.at(v)+4)+'">'+fmt(v)+'</text>';
 out+='<path stroke="#486679" stroke-width="1.6" stroke-dasharray="5 5" d="M'+X.at(target[x])+' 30V377 M80 '+Y.at(target[y])+'H640"/>';
 for(const k of ids.filter(k=>!data[k].front).concat(ids.filter(k=>data[k].front))){
   const q=data[k],tip=k+' · '+fmt(q.v[x])+' / '+fmt(q.v[y]),a=X.at(q.v[x]),b=Y.at(q.v[y]);
   out+='<g transform="translate('+a+' '+b+')">'+(q.front?'<path d="M0 -7L7 0L0 7L-7 0Z" fill="#007664"/>':'<circle r="4.8" fill="#768f9f" stroke="white"/>')+'<circle data-id="'+k+'" r="7" tabindex="0" role="button" aria-label="'+tip+'" fill="transparent"><title>'+tip+'</title></circle></g>';
 }
 if(r.valid)out+='<circle pointer-events="none" r="10" stroke="#c7531d" stroke-width="3" fill="none" cx="'+X.at(r.v[x])+'" cy="'+Y.at(r.v[y])+'"/>';
 el('plot').innerHTML=out;
 el('summary').textContent='На границе по четырём целям '+ids.filter(k=>data[k].front).length+' из '+ids.length+' точек';
 el('chartNote').textContent=key+' · '+(r.valid?(r.front?'на границе':'вне границы'):'вне сравнения')+' · '+titles[x]+' '+fmt(r.v[x])+' · '+titles[y]+' '+fmt(r.v[y]);
 const table=(headers,rows)=>'<table><thead><tr>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(cols=>'<tr>'+cols.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
 let card='<h2>'+key+' · '+r.label+'</h2><small>Описание '+(r.scope==='ROUND'?'круга':'варианта')+' · <a href="'+r.source+'">Открыть отчёт</a></small>';
 card+=table(['Ось','R','Цель','Запас'],titles.map((t,i)=>[t,fmt(r.v[i]),fmt(target[i]),'<span class="'+(r.mask[i]==='1'?'ok':'bad')+'">'+fmt(r.gap[i])+'</span>']));
 card+=table(['Первичный гейт','Запас','Статус'],gate.map((t,i)=>[t+(i===4?(el('family').value==='S5'?' ≥ 0,7':' ≥ 1'):''),fmt(r.gates[i][1]),r.gates[i][0]?'<b>Да</b>':'<span class="bad">Нет</span>']));
 card+='<p>Экономика — '+status[r.economic]+'. Далее — '+status[r.later]+'. Техническая проверка — '+status[r.tech]+'.</p><p class="note">Нет статуса означает отсутствие записи. Решения приняты до округления.</p>';
 const s=r.stress;
 if(s){
   const loss=(ok,v)=>ok?(v.length?v.join(', '):'нет'):'нет исходного плюса';
   card+='<h2>Хрупкость суммы net</h2><p>После комиссий и налога, без ставки. Весь R '+fmt(100*s.net)+' п.п. · 2015–18 '+fmt(100*s.half[0])+' · 2019–21 '+fmt(100*s.half[1])+'</p>';
   card+='<p>Плюс теряется без одного года — '+loss(s.net>0,s.Y.map(i=>2015+i))+'. Без одной бумаги — '+loss(s.signP,s.P)+'.</p>';
   card+=table(['Блоки','Исходная','maxT','Холм'],s.grids.map((g,i)=>[i?'4 периода':'7 лет',...g.map(n=>n+'/'+(i?16:128))]));
   card+='<small>Доли при инверсии знаков. maxT сравнивает с максимумом по всем строкам, Холм учитывает число проверок. Семья из 156 строк включает 135 центров и 21 разность с контролем. Изъятия недостижимы, без переигрывания. Повторный поиск не позволяет объявить статистическое подтверждение.</small>';
 }else card+='<strong class="bad">C109 исключён из статистической проверки.</strong>';
 el('card').innerHTML=card;
}
for(const id of ['x','y']){
 el(id).innerHTML=opts(titles);
 el(id).onchange=()=>{const other=id==='x'?'y':'x';if(el(other).value===el(id).value)el(other).value=String((+el(id).value+1)%4);draw()};
}
el('window').onchange=reset;el('family').onchange=reset;el('centre').onchange=draw;
el('plot').onclick=e=>{const k=e.target.getAttribute('data-id');if(k)select(k)};
el('plot').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();el('plot').onclick(e)}};
el('x').value='2';el('y').value='1';reset();
</script></body></html>'''


if __name__ == '__main__':
    rows = projection()
    if not all(r['source'] in ['retro_centres.md','c124_report.md','c125_report.md',
                               'c126_report.md','c128_report.md'] for r in rows.values()):
        raise ValueError('report name')
    content = json.dumps(rows,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    Path(__file__).with_suffix('.html').write_text(PAGE.replace('__DATA__',content),encoding='utf-8')
    print('R',len(rows),'stats',sum(v['stress'] is not None for v in rows.values()))
