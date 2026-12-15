# R10A: согласование только форматов

Основная реализация не импортирует независимую.
Числа/код с econometrics до сверки не передаются.
Приняты branch=2016/2018, block=2015Q1… или2016/2018,
h=1,5,22. Ключ блока branch,block,h.

Крупные таблицы внеgit:
data/regen/gl3v_gibrid/r10a/<run>/forecast.parquet,
measured.parquet,history.parquet.
Малые таблицы в reserve/r10a/out/<run>/.
run содержит SHA карточки и уникальный UTC-суффикс.
Готовый каталог не перезаписывается.

forecast: branch,block,h,ticker,t,d,tp,Y,M,Z,reason,
R,P,support,e,z_precision,E5,E22,E63,
E5_back,E22_back,E63_back,
P0,A,B,C,V,P0_idx,A_idx,B_idx,C_idx,V_idx,
label_status.
Ключ branch,block,h,ticker,t. tp/Y пусты вне
блока либо за префиксом. back0/1/2: собственное
окно/расширяющееся среднее/фиксированныйприор.
idx —5/22/63. R/P неизвестные NaN, support0/1.
reason: unknown,no_day,no_late,zero,invalid,ok.
unknown означает нетd либоразрывIRAO; no_day —
нет наблюдаемых меток нужной сетки наd.
При пересекающихся дефектах приоритет
invalid,no_late,zero; rawflags могут дополнять.

params: branch,block,h,ticker,cell,n,idx,
s5,s22,s63,q5,q22,q63,queries,labeled.
Ключ блока+ticker+cell. cell=str(tuple):
(),(0,),(1,),(0,0),(0,1),
(0,z,'R',r),(0,z,'P',p).
Все13ячеек, включаяпустые. n — обучение,
queries — всеtблока, labeled —tpвблоке,
включаяY=0. idx — реально применяемыйиндекс
пригоднойячейки с возвратами п.16.

support.csv: тотже ключ, n_dates,active,
n_zero,n_break,first_target,last_target.
Дата источника указывается после созревания.
Новые состояния модели из этих полей не строятся.

input_SHA: end,source,ticker,rows,sha256;
ticker=ALL для S01_RV_P000; остальные
source=BARS_S02_P000.
first_available: end,ticker,d,R,support,E5,E22,E63;
d первая пригодная измеренная сессия,
R/support первые фактические запросы,
E_m первая заявка со штатным окном.
Пустое означает не установлено в префиксе.

ledger: branch,block,h,kind,rule,ticker,month,
m17,day,within,n,changed,idx,attempts,
full_openings,test2019_openings,
source_loss_keys,status,precision.
Правила loss E5,E22,E63,P0,A,B,C,V;
контрасты A-P0,B-A,C-B,C-V.
Пустые ticker/month — пустаястрока, неALL.
Вклад на срезе использует веса исходного блока.
В month/ticker day/within рассчитываются для
подмножества на техже весах. Общийконтраст
аддитивен; части не обязаны быть аддитивны
между произвольными подмножествами.
Дляпустойподдержки NaN/status, запись остаётся.

decision: h,hyp,branch,names,wins,lower,within,accept;
names —положительные и изменённые имена,
wins —полные внутренние кварталы,
lower/within — внешние строгие сравнения,
accept — критерийветви. Отдельно hypothesis.csv
объединяет две ветви, не меняет прогнозы.
Для C сравнения проверяются совместно.

manifest: relative_path,storage,bytes,sha256.
Всеуказанные схемы допускают дополнительные
поля аудита без изменения ключей/значения полей.
