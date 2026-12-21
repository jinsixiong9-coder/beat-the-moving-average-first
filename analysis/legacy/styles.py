"""Chinese typesetting of the temporal Transformer report, rendered from the archived arrays, not screenshots."""
from pathlib import Path
from functools import lru_cache
import re, json, csv, math, hashlib
import numpy as np
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
D=Path('tmp/pdfs');D.mkdir(exist_ok=True,parents=True)
# Fonts and page geometry
for n,f,i in [('S','Supplemental/Songti.ttc',6),('SB','Supplemental/Songti.ttc',1),('ST','Supplemental/Songti.ttc',0),('Hei','STHeiti Medium.ttc',1),('H','STHeiti Light.ttc',1),('R','Supplemental/Times New Roman.ttf',0),('B','Supplemental/Times New Roman Bold.ttf',0),('I','Supplemental/Times New Roman Italic.ttf',0),('AR','Supplemental/Arial.ttf',0)]:
    pm.registerFont(TTFont(n,'/System/Library/Fonts/'+f,subfontIndex=i))
W,L=A4; M=55; right=W-M; full=W-2*M; gap=20; cw=(full-gap)/2; X=M+cw+gap
black='#141414';gray='#373737';soft='#494949';rule='#676767';grid='#D8D8D8';white='#FFFFFF'
title='蛋白质距离预测中的三种评测陷阱'
out=D/('轨迹预测的评测陷阱'+'.pdf'); C=canvas.Canvas(str(out),pagesize=A4,pageCompression=1,initialFontName='S',initialFontSize=10.5)
C.setTitle(title);C.setAuthor('');C.setSubject('基于32个ATLAS条目与96条模拟轨迹的计算研究（未发表稿）');C.setCreator('计算研究报告');C.setKeywords('蛋白质动力学；预测评测；移动平均；跨蛋白泛化；自相关')
missing=set();pieces=[]; bad=[];positions=[]
@lru_cache(None)
def color(s):return colors.HexColor(s)
@lru_cache(None)
def width(t,font='S',sz=10.5):return pm.stringWidth(t,font,sz)

def put(x,y,s,font='S',sz=10.5,align='l',ink=black,tk=0):
    s=str(s);w=width(s,font,sz)+(len(s)-1)*tk
    if align=='c':x-=w/2
    if align=='r':x-=w
    for ch in s:
        if ord(ch) not in pm.getFont(font).face.charWidths:missing.add((font,ch))
    if x<39 or x+w>W-39 or y<19 or y>L-20:bad.append(('edge',C.getPageNumber(),round(x,2),round(y,2),round(x+w,2),s))
    p=C.beginText(x,L-y);p.setFont(font,sz);p.setFillColor(color(ink));p.setCharSpace(tk);p.textOut(s);p.setCharSpace(0);C.drawText(p);pieces.append((C.getPageNumber(),x,y,x+w,s,font,sz));return x+w

def ln(x1,y1,x2,y2,ink=black,lw=.55,dash=None):
    C.saveState();C.setLineWidth(lw);C.setStrokeColor(color(ink));
    if dash:C.setDash(dash)
    C.line(x1,L-y1,x2,L-y2);C.restoreState()
def dot(x,y,r,ink=black,stroke=None):
    C.saveState();C.setFillColor(color(ink));C.setLineWidth(.5)
    if stroke:C.setStrokeColor(color(stroke))
    C.circle(x,L-y,r,fill=1,stroke=int(stroke!=None));C.restoreState()
def rect(x,y,w,h,ink=black):
    C.setFillColor(color(ink));C.rect(x,L-y-h,w,h,fill=1,stroke=0)
def graph(xs,ys,lw=.9,ink=black,dash=None,alpha=1):
    C.saveState();C.setLineCap(1);C.setLineJoin(1);C.setStrokeColor(color(ink));C.setLineWidth(lw)
    if dash:C.setDash(dash)
    if alpha!=1:C.setStrokeAlpha(alpha)
    pa=C.beginPath();pa.moveTo(xs[0],L-ys[0])
    for x,y in zip(xs[1:],ys[1:]):pa.lineTo(float(x),L-float(y))
    C.drawPath(pa,fill=0,stroke=1);C.restoreState()
# Typesetting: non-breaking number/unit and text-symbol clusters, no leading punctuation.
openp='（［《“〈【〔「'; closep='、。，；：？！）》］】》”％…」℃'
pat=re.compile(r'\{([^{}]+)\}|\[([0-9,， -]+)\]|([A-Za-z0-9αΔλμρσÅ±×−+/_.%\-]+)|(.+?)',re.S)
def tokens(s,sz=10.5,bold=False,sans=False):
    zh=('Hei' if bold else 'H') if sans else ('SB' if bold else 'S'); en=('AR' if sans else 'B' if bold else 'R')
    raw=[]
    for q in pat.finditer(s):
        group,ref,abc,char=q.groups();dy=0;ss=sz
        if group:
            if group.startswith('b:'):f='Hei';v=group[2:];ty='zh'
            elif group.startswith('s:'):f='SB';v=group[2:];ty='zh'
            elif group.startswith('i:'):f='I';v=group[2:];ty='en';ss=sz*1.045
            elif group.startswith('_:'):f='I';v=group[2:];ty='ref';ss=sz*.77;dy=.26*sz
            elif group.startswith('m:'):f='S';v=group[2:];ty='zh'
            else:f=en;v=group;ty='en';ss=sz*(1 if sans else 1.045)
        elif ref:
            f='R';v='['+ref+']';ty='ref';ss=sz*.72;dy=-.36*sz
        elif abc:
            f=en;v=abc;ty='en';ss=sz*(1 if sans else 1.045)
        else:
            f=zh;v=char;ty='zh';
            if char==' ':ty='sp';f=en
        raw.append((v,f,ss,dy,ty,width(v,f,ss)))
    return raw

def gapval(a,b,sz):
    if not a or not b:return 0
    if a[4] in ('sp','ref') or b[4] in ('sp','ref'):return 0
    if a[0][-1] in openp+closep or b[0][0] in closep+openp:return 0
    if a[4]!=b[4]:return .18*sz
    if a[4]==b[4]=='en':return .22*sz
    return 0

def measure(t,sz):return sum(v[5]+(gapval(t[i-1],v,sz) if i else 0) for i,v in enumerate(t))
def draw_tokens(x,y,t,sz,ink=black,target=None):
    actual=measure(t,sz)
    add=(target-actual)/(len(t)-1) if target and len(t)>1 else 0
    # Keep contiguous runs within one PDF text operation when spacing is uniform.
    pos=[];last=None
    for a in t:
        if last:x+=gapval(last,a,sz)+add
        pos.append((x,a));x+=a[5];last=a
    z=0
    while z<len(pos):
        x0,a=pos[z];v,f,ss,dy,ty,w=a;z+=1
        while z<len(pos) and len(a[0])==1 and len(pos[z][1][0])==1 and pos[z][1][1:5]==a[1:5] and abs(pos[z][0]-pos[z-1][0]-pos[z-1][1][5]-add)<.0001:
            v+=pos[z][1][0]; z+=1
        put(x0,y+dy,v,f,ss,'l',ink,add if len(a[0])==1 else 0)
    return x

def line(x,y,s,sz=10.5,place='l',bold=False,ink=black,sans=False):
    t=tokens(s,sz,bold,sans);w=measure(t,sz);x=x-w/2 if place=='c' else x-w if place=='r' else x
    return draw_tokens(x,y,t,sz,ink)

def wrap(s,w,sz,indent):
    t=tokens(s,sz);lines=[];n=len(t);i=0
    while i<n:
        while i<n and t[i][4]=='sp':i+=1
        if i>=n:break
        span=w-(indent*sz if not lines else 0);best=i;used=0
        for j in range(i,n):
            tok=t[j];used+=tok[5]+(gapval(t[j-1],tok,sz) if j>i else 0)
            if used>span+sz*.75 and j>i:break
            if j+1<n and (t[j+1][0][0] in closep or t[j+1][4]=='ref' or tok[0][-1] in openp):continue
            if used>span and used-span>min(sz*.75,(j-i)*sz*.045):continue
            best=j+1
        if best<=i:best=max(i+1,j-1)
        if n-best in (1,2,3) and measure(t[best:],sz)<sz*3.5:
            k=best-1
            while k>i+3 and (t[k][0][0] in closep or t[k][4]=='ref' or t[k-1][0][-1] in openp or measure(t[k:],sz)<sz*3.5):k-=1
            if measure(t[k:],sz)<w and span-measure(t[i:k],sz)<sz*3.5:best=k
        r=t[i:best]
        while r and r[-1][4]=='sp':r=r[:-1]
        lines.append((r,span)); i=best
    return lines

def para(x,y,w,s,sz=10.35,leading=16.3,indent=2,ink=black):
    seg=wrap(s,w,sz,indent)
    for i,(r,span) in enumerate(seg):
        pos=x+(indent*sz if i==0 else 0);target=span if (i<len(seg)-1 or measure(r,sz)>span) else None
        if target and abs(target-measure(r,sz))>2.2*sz:print('Spacing',s[:12],round(target-measure(r,sz),1),''.join(a[0] for a in r))
        draw_tokens(pos,y+i*leading,r,sz,ink,target)
        positions.append((C.getPageNumber(),float(pos),round(y+i*leading,1),''.join(a[0] for a in r)))
    return y+(len(seg)-1)*leading

def sec(x,y,num,name):
    a=put(x,y,num,'B',14);put(a+9,y,name,'Hei',13.0)
def sub(x,y,num,name):
    a=put(x,y,num,'B',11.55);put(a+6.4,y,name,'Hei',10.95)
def caption(y,s):line(W/2,y,s,10.1,'c',True)
def start(num,topic):
    C.bookmarkPage('page'+str(num));C.addOutlineEntry(topic,'page'+str(num))
    if num==1:
        line(M,35,'研究短文（未发表）',8.9,ink=gray);line(right,35,'2026年12月',9.0,'r',ink=gray)
    else:
        line(M,35,title,8.8,ink=gray);line(right,35,'跨轨迹与跨蛋白评测',8.9,'r',ink=gray)
    ln(M,43,right,43,black,.63);put(W/2,L-30,str(num),'R',10.6,'c',gray)

def end():C.showPage()

def ref(y,n,lines,url):
    put(M,y,f'[{n}]','R',9.35)
    for i,s in enumerate(lines):
        r=put(M+18,y+i*12.3,s,'R',9.35)
        if r>right:print('REF overlong',r-right)
    C.linkURL(url,(M+17,L-y-12.3*(len(lines)-1)-2.1,right,L-y+8.4),relative=0,thickness=0)
    return y+len(lines)*12.3+2.1

