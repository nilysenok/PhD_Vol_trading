# Предварительный CHECK единицы сделки, только синтетика
G1 CHECK обе реализации, заранее заданный ряд 0,1,1/2,1/4,0
с переходом через ночь. Одна непрерывная сделка, оборот 2,
комиссия 0,001, совпадение результата и дневного net в пределах 2e−12.
G2 CHECK незакрытая граница, число сделок и удержание экспозиции.
Никакой проверки гипотез C121 или изменения финансового договора.

G1 PASS. Комиссии 0,001, net 0,005717416979110692,
расхождение ≤1,74e−18. Один вход, одна сделка.
G2 PASS. До финального выхода комиссия 0,000875,
net 0,0009878955148353123, расхождение ≤8,68e−19.
Перенос даёт экспозицию 0,5 в обоих случаях.
Проверены I и _one напрямую, не подключение дробного x
в генератор или приёмник. Без истории.

CHECK из корня с PYTHONPATH=docs/plany/diap/krugi

```python
from c104_book import finance
from c107_independent_book import _one
import pandas as pd,numpy as np
E,I=finance()
t=pd.to_datetime(['2015-03-02 18:10','2015-03-02 18:20','2015-03-02 18:30','2015-03-03 10:00','2015-03-03 10:10'])
b=pd.DataFrame(dict(vremya=t,den=t.normalize(),open=[100.,102.,101.,103.,104.],close=[101.,100.,102.,102.,107.],div=[0.,0.,0.,.01,0.]))
for n in (5,4):
 x=np.array([0.,1.,.5,.25,0.])[:n]
 r=b.iloc[:n]
 y=I.v_dni(r,x)
 a=I.sdelki_iz_pozicij({'T':r},{'T':x},{'T':np.zeros(n,np.int8)})
 _,d,_,tr=_one('T',r,x)
 assert len(a)==len(tr)==1 and pd.isna(a.vyhod.iat[0])==(n==4)
 assert y.vhody.sum()==1 and y.eksp.iat[-1]==.5
 delta=max(abs(a.rezultat.iat[0]-tr[0]['rezultat']),abs(a.rezultat.iat[0]-y.net.sum()),abs(y.net-d.net).max())
 assert delta<2e-12 and abs(y.komissiya.sum()-.0005*(2 if n==5 else 1.75))<1e-15
 print(n,delta,y.komissiya.sum(),y.net.sum(),y.eksp.iat[-1])
```
