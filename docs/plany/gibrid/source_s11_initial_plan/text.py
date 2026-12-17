"""Pure HTML-to-visible-text extraction; no HTTP or file readers."""
from html.parser import HTMLParser
import re


class Visible(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True);self.parts=[];self.hidden=0
    def handle_starttag(self,tag,attrs):
        if tag in ('script','style','noscript'):self.hidden+=1
        elif not self.hidden and tag in ('br','p','div','li','h1','h2','h3','h4'):self.parts.append(' ')
    def handle_endtag(self,tag):
        if tag in ('script','style','noscript') and self.hidden:self.hidden-=1
        elif not self.hidden and tag in ('p','div','li','h1','h2','h3','h4'):self.parts.append(' ')
    def handle_data(self,data):
        if not self.hidden:self.parts.append(data)


def visible(body):
    if not isinstance(body,bytes):raise ValueError('STOP_S11_BODY_TYPE')
    parser=Visible();parser.feed(body.decode('utf-8-sig'));parser.close()
    return re.sub(r'\s+',' ',''.join(parser.parts).replace('\u2013','-').replace('\u2014','-')).strip()
