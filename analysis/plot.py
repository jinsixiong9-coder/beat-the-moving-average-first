"""Vector figures from archived per-entry scores only. Run: python plot.py"""
from pathlib import Path
import os,sys,math
ROOT=Path(__file__).resolve().parent;os.chdir(ROOT/'legacy');sys.path.insert(0,str(Path.cwd()))
from util import read,NEW,PANEL,np,spr,gain,Q
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
import reportlab
fontdir=Path(reportlab.__file__).parent/'fonts'
pdfmetrics.registerFont(TTFont('Vera',str(fontdir/'Vera.ttf')))
pdfmetrics.registerFont(TTFont('VeraBold',str(fontdir/'VeraBd.ttf')))
DEST=ROOT.parent/'paper'/'figures';DEST.mkdir(parents=True,exist_ok=True)
ink='#162e3e';tint='#567080';teal='#007478';orange='#B85721';line='#d6dfe4';gray='#869ba8'

def canvas(name,w,h):
    global c
    c=Canvas(str(DEST/(name+'.pdf')),pagesize=(w,h),invariant=1,initialFontName="Vera");c.setAuthor('Aaron Wu');c.setTitle(name)
def text(x,y,s,size=9,col=ink,a='l',b=False):
    c.setFillColor(HexColor(col));c.setFont('VeraBold' if b else 'Vera',size*.94)
    {'l':c.drawString,'m':c.drawCentredString,'r':c.drawRightString}[a](x,y,str(s))
def rule(x,y,u,v,col=line,sw=.5):
    c.setStrokeColor(HexColor(col));c.setLineWidth(sw);c.line(x,y,u,v)
def mark(x,y,solid=True,r=2.8,col=teal):
    c.setStrokeColor(HexColor(col));c.setLineWidth(1.1);c.setFillColor(HexColor(col if solid else '#ffffff'));c.circle(x,y,r,stroke=1,fill=1)
def frame(name,points,xlabel,ylabel,xrange,yrange,xticks,yticks):
    canvas(name,447,187);L,R,B,T=48,440,34,157
    X=lambda x:L+(R-L)*(x-xrange[0])/(xrange[1]-xrange[0]);Y=lambda y:B+(T-B)*(y-yrange[0])/(yrange[1]-yrange[0]);
    text(48,174,ylabel,9.7,ink,'l',True);mark(303,177,True,2.65);text(311,174,'Primary (24)',8.5);mark(381,177,False,2.65,orange);text(389,174,'Pilot (8)',8.6)
    for y in yticks:
        yy=Y(y);rule(L,yy,R,yy,gray if y==0 else line,.9 if y==0 else .5);text(L-7,yy-3,('+' if y>0 else '')+str(y),8.6,tint,'r')
    for x in xticks:
        xx=X(x);rule(xx,B,xx,T,gray if x==0 and xrange[0]<0 else line,.8 if x==0 else .4);text(xx,B-12,f'{x:g}',8.6,tint,'m')
    text((R+L)/2,4,xlabel,9.4,ink,'m');
    for k,x,y in points:
        assert L<=X(x)<=R and B<=Y(y)<=T;mark(X(x),Y(y),k in NEW,2.55,teal if k in NEW else orange)
    c.showPage();c.save()
ss=read('short_by_entry.csv');lin=read('linear.csv');shift=lambda k:np.mean([float(r['rms_shift']) for r in lin if r['id']==k and int(r['ntrain'])==1]);pts=[(r['id'],shift(r['id']),gain(float(r['OLS1']),float(r['A']))) for r in ss];assert abs(spr([x for k,x,y in pts if k in NEW],[y for k,x,y in pts if k in NEW])+.912173913043)<1e-9
frame('shift',pts,'Mean train-to-test shift (training standard deviations, RMS)','OLS vs. 12-frame mean: MAE reduction (%)',(0,3),(-50,9),np.arange(0,3.1,.5),[-50,-40,-30,-20,-10,0,5])
frame('association',[(r['id'],float(r['x']),float(r['y'])) for r in read('association_points.csv')],'12-frame mean vs. MLP: MAE reduction (%)','T+ vs. MLP: MAE reduction (%)',(-6.5,7.5),(-8,1),range(-6,8,2),range(-8,2,2))
canvas('folds',470,165);y0=130;L=56;R=304;xx=lambda v:L+(v+4)*(R-L)/12
text(3,154,'Horizon',8.8,ink,'l',True);text((L+R)/2,154,'Entry-level MAE reduction (%)',9.1,ink,'m',True);text(352,154,'Mean',8.8,ink,'r',True);text(386,154,'Wins',8.8,ink,'r',True);text(469,154,'Fold range',8.7,ink,'r',True)
for x in range(-4,9,2):
    rule(xx(x),23,xx(x),145,gray if not x else line,.95 if not x else .5);text(xx(x),10,('+' if x>0 else '')+str(x),8.7,tint,'m')
for i,h in enumerate([100,1000,5000]):
    vals={r['id']:gain(float(r['Mix']),float(r['Equal'])) for r in read('matched_by_entry.csv') if r['mode']=='mae' and int(r['ps'])==h};assert len(vals)==32
    yy=y0-i*44;text(3,yy-3,f'{h/1000:g} ns',9.3,ink,'l',True);fy=[]
    for q in range(4):
        v=[x for k,x in vals.items() if Q[k]==q];mu=float(np.mean(v));fy.append(mu);y=yy+(1.5-q)*7.5
        for a in v:mark(xx(a),y,False,1.8,teal)
        c.setFillColor(HexColor(orange));x=xx(mu);s=3.25;p=c.beginPath();p.moveTo(x,y+s);p.lineTo(x+s,y);p.lineTo(x,y-s);p.lineTo(x-s,y);p.close();c.drawPath(p,fill=1,stroke=0)
    text(352,yy-3,f'{np.mean(fy):+.2f}%',9.7,ink,'r',True);text(386,yy-3,f'{sum(v>0 for v in vals.values())}/32',9.1,ink,'r');text(469,yy-3,f'{min(fy):+.2f} to {max(fy):+.2f}',9.1,ink,'r')
    if i<2:rule(2,yy-22,469,yy-22)
c.showPage();c.save()
