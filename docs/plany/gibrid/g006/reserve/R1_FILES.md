# Контракт R1. Git g006/reserve/r1/

Порядок строк ticker,date,tp по возрастанию.
Столбцы по n,pravilo в лексикографическом порядке имён при данном n.
Повторные группы нумеруются именем первого элемента.
Периоды all,H1,H2 по date. subset all,unique.
CSV записывать без индекса с LF. В матрицах сжатого
кэша data/regen/gl3v_gibrid/g006/r1 использовать float64.

* roster.csv — n,pravilo,family,digest,first (SHA little-endian по F).
* close.csv — left,right для max|Xj−Xk|≤1e−10 включая точные дубли.
* rank.csv — period,subset,matrix,kind,p,trace,entropy,participation,k90,space. matrix=F,E,X,D. kind=C,R. space есть размер с учётом граничных совпадений, 0 при нулевом следе.
* spectrum.csv — period,subset,matrix,kind,k,value в убывающем порядке, k от 1.
* constants.csv — period,subset,matrix,pravilo. Список для каждого исходного набора до формирования C,R.
* clusters.csv — subset,matrix,pravilo,cluster,size для X,D при all по времени для всех неконстант. cluster имя первого члена.
* transfer.csv — matrix,fraction для X,D.
* groups.csv — axis,key,n,dates,mass,B,H,J,below,above. axis=half,state,cross,side,shock. key=H1/H2,0..7,H1_0…H2_7,up/down/same (y>f0, y<f0, y=f0),single/few/many/rest. B,H,J вклады без перенормировки, below,above частоты y<a,y>b внутри подмножества. Пустые ячейки с нулевыми n,dates,mass и NaN у остальных величин.
* families.csv — family,half,state,n,dates,ratio,delta,persistent. Средние внутри подмножества с нормировкой, persistent=1,0 или пустое при недостатке дат.
* pairs.csv — left,right,corr,gain по всем неупорядоченным парам технических семейств (порядок меньшего n первым). corr средних D, пустая у констант.
* registry.csv — id,period,h,statistic,value,reason для R1_G1…G3. statistic=dimension,gain,rho.
* manifest.csv — file,sha256,rows,cells по всем файлам выше и кэшу, без самого манифеста. В NPZ считать размер данных, включая строковые имена.
* Кэш {period}_{subset}_{matrix}.npz содержит names (в порядке C), active (имена R), upper (np.triu_indices(len(active),1)), basis (p × space, для X,D по C; для F,E пустой p × 0). Для полугодий active,upper пустые. Для X,D в unique повторить C,R и проектор. Проекторы сравнивать через U U' с абсолютным допуском 1e−8.
