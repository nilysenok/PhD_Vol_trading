import csv
rows=list(csv.DictReader(open('coverage.csv')))
for y in range(2014,2019):
    prefix=[r for r in rows if r['release'][:4]==str(y)]
    valid=[r for r in prefix if r['status']=='resolved']
    print(y,len(valid),sum(int(r['in_year']) for r in valid),
          sum(int(r['n0']) for r in valid),sum(int(r['n1']) for r in valid),
          [r['delay_days'] for r in valid],
          [r['release'] for r in prefix if r['status']!='resolved'])
print('max_grid_residual',max(float(r['residual_rate8']) for r in rows if r['residual_rate8']))
