import fitz
from parser51 import read

def test_chart():
    with fitz.open() as pdf:
        p=pdf.new_page(width=612,height=792)
        p.insert_text((100,80),'Figure 2.',fontsize=10)
        p.insert_text((405,680),"2015",fontsize=8)
        for q in range(7):
            y=600-30*q
            p.draw_line((90,y),(520,y))
            p.insert_text((525,y+3),str(q),fontsize=8)
        for x,t in ((150,'2014'),(250,'2015')):
            p.insert_text((x-9,625),t,fontsize=8)
            p.insert_text((x-9,280),t,fontsize=8)
            p.draw_circle((x,300),2,fill=(0,0,1))
            p.draw_circle((x,585),2,fill=(0,0,1))
            p.draw_circle((x,570),2,fill=(0,0,1))
        assert read(p,'2014-03-19')['rows']==[[2014,4,1],[2014,8,1],[2015,4,1],[2015,8,1]]

test_chart()
print('synthetic axis pass')
