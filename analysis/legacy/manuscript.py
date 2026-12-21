from styles import *
from util import read,NEW,OLD,PANEL,Q,H
from collections import defaultdict
accent='#105263';middle='#4E6E76';grid='#CED7D9';iron='#4E555B';dark='#1C2F35';light='#E6EFF1'
def fmt(v,d=2,sign=False):
    v=float(v);return (('−' if v<0 else '+' if v>0 and sign else '')+f'{abs(v):.{d}f}')
def sg(v,d=2):return fmt(v,d,True)
def f(v):return fmt(v,5)
def small(y,text,sz=9.0,lead=13.6):return para(M,y,full,text,sz,lead,0,ink=gray)
def col(x,y,t,sz=10.23,lead=16.2,indent=2):return para(x,y,cw,t,sz,lead,indent)
def wide(y,t,sz=10.38,lead=16.5,indent=2):return para(M,y,full,t,sz,lead,indent)
def tab(y,cap,cols,rows,size=9.5,step=17.3,seps=(),strong=()):
    caption(y,cap);ln(M,y+10,right,y+10,black,.85);y+=25
    for x,text,align in cols:line(M+x,y,text,size,align,True)
    ln(M,y+7,right,y+7,black,.48);y+=3
    for i,row in enumerate(rows):
        assert len(row)==len(cols)
        if i in seps:ln(M,y+6,right,y+6,rule,.42);y+=2
        y+=step
        for j,(s,(x,_,align)) in enumerate(zip(row,cols)):
            line(M+x,y,s,size,align,i in strong)
    ln(M,y+8,right,y+8,black,.85);return y+8

def bottom(y):print('page',C.getPageNumber(),'last',y);end()
def jso(p):return json.loads(Path(p).read_text())
S=jso('summary_100ps.json');assert jso('verified.json')['status']=='pass'
short=S['new']['paired'];R={ (r['regime'],int(r['ps']),r['model'],r['reference']):r for r in read('ns_pairs.csv')}
T={ (r['mode'],int(r['ps']),r['model'],r['reference']):r for r in read('matched_pairs.csv')}
orr={(r['panel'],r['candidate']+r['reference'],int(r['ps'])):r for r in read('paired.csv')}
P=jso('verified.json');assert P['n_selected']==1224 and P['max_gap']<5e-8
A={r['panel']:r for r in read('association.csv')};pt=read('association_points.csv');L0=[r for r in read('linear.csv') if r['ntrain']=='1']

def p1():
    start(1,'研究问题与基线选择')
    put(W/2,85,title,'ST',21.4,'c',tk=.85)
    line(W/2,113,'基于32个ATLAS条目的跨轨迹与跨蛋白实验',12.1,'c',ink=gray)
    y=para(M+13,149,full-26,'{s:摘要}　预测蛋白质片段间距离时，测试集的划分、参照方法和样本计数会改变我们对模型能力的判断。在24个主要条目上，预测{100 ps}后的距离，多层感知机相对保持当前值的平均误差降幅为11.36%，相对最近12帧的均值却只有1.13%，后者的重采样区间包含零。将测试单位换成未参与拟合的蛋白质后，预测{1 ns}后的距离，九种窗口均值的等权平均已比12帧均值降低误差6.39%。从其他蛋白质学习组合权重，在此基础上再降低1.14%。神经网络在相同的历史信息下，未能稳定超过这一线性组合。结果支持将历史跨度与学习方法分开评估。',10.05,15.7,0)
    y+=22;line(M+13,y,'{s:关键词}　分子动力学；时间序列预测；跨蛋白泛化；移动平均；自相关',9.85)
    ln(M,y+14,right,y+14,rule,.45)
    sec(M,y+42,'1','预测的是什么，测试时能看到什么？')
    y=wide(y+65,'给定一段分子动力学轨迹，最简单的预测是沿用当前帧。但当前值也包含快速涨落，最近几帧的均值可能更有用。若只和当前帧比较，模型平滑波动的能力就容易被误读为学到了新的运动规律。因此，基线和数据划分应与实际预测任务相符[1]。')
    y=wide(y+19,'我们沿用ATLAS数据库[2]的32个条目，每项有3条{100 ns}的模拟轨迹，间隔{10 ps}采样。将模拟链按序列分为近等长的三段，计算各段Cα原子的几何中心，预测三对中心之间的距离。模型只读距离历史，不读序列。任务是给出未来三个标量的点预测，不是生成三维构象。')
    y=wide(y+19,'条目分两批选取。第二批24项为主要组，预先指定{100 ps}为主时距。每项独立训练，三条轨迹轮换训练、验证、测试，共六折。输入连续12帧，跨度{110 ps}。多层感知机（MLP）和带位置编码的Transformer（T+）参数量均约为{5 350}。前期8项单列。后文用全部32项检验拆窗偏差、延长时距并测试新蛋白，这些分析均属探索性。')
    sec(M,y+28,'2','参照方法决定了“提高多少”')
    y=wide(y+51,'以条目为单位，记候选模型和基线的平均绝对误差分别为{i:E}{_:i}{(C)}和{i:E}{_:i}{(B)}。先对所有测试起点、三个距离及各折取平均，再计算配对降幅。正值表示模型误差更小。')
    y+=27;put(W/2,y,'gᵢ = 100 × [1 − Eᵢ(C) / Eᵢ(B)]  %','R',12.4,'c');put(right-2,y,'(1)','R',10.0,'r')
    rr=[]
    for h in [10,50,100]:
        a=orr['new','MA',h];b=orr['new','MH',h];rr.append([str(h),f(b['reference_A']),f(a['reference_A']),f(a['candidate_A']),sg(b['gain_pct']),sg(a['gain_pct']),fmt(a['lo_pct'])+' 至 '+fmt(a['hi_pct'])])
    y=tab(y+26,'表1　同一组MLP预测相对两种基线的表现（主要组，24项）',[(2,'时距（ps）','l'),(97,'当前值','r'),(158,'12帧均值','r'),(216,'MLP','r'),(298,'对当前值（%）','r'),(383,'对均值（%）','r'),(481,'后者95%区间','r')],rr,9.28,18.1)
    y=small(y+17,'注：当前值、12帧均值和MLP三列为平均绝对误差（MAE，Å）。降幅是逐条目计算后的等权均值，并非两列平均误差之比。区间由条目配对重抽{50 000}次得到，仅描述结果对条目构成的敏感性。')
    y=wide(y+24,'在主时距上，MLP比T+更准的有22项，但胜过12帧均值的只有17项。T+与均值相比，平均降幅为−0.06%。前期8项甚至出现反向结果：12帧均值的MAE为{0.18612 Å}，低于MLP的{0.18629 Å}。架构排名较一致，不等于模型在简单平滑之外还有稳定的预测能力。')
    bottom(y)

def scat(top):
    ht=105
    for j in [0,1]:
        x=M+j*(cw+gap);left=x+24;xr=x+cw-8;bottom=top+ht
        if j==0:
            def a(k,c):return np.mean([float(z[c]) for z in L0 if z['id']==k])
            values=[(k,a(k,'rms_shift'),100*(a(k,'test_OLS_mae')/a(k,'test_A_mae')-1)) for k in PANEL];xmin,xmax=0,3.;ymin,ymax=-10,50;tx=[0,1,2,3];ty=[-10,0,10,20,30,40,50];lab='训练与测试的标准化均值差';head='（a）OLS相对均值的误差增幅（%）';labels={'3bpj_B':(-5,3,'r'),'1puc_A':(-6,2,'r')}
        else:
            values=[(r['id'],float(r['x']),float(r['y'])) for r in pt];xmin,xmax=-6.5,7.5;ymin,ymax=-8,1;tx=[-6,-3,0,3,6];ty=[-8,-6,-4,-2,0];lab='12帧均值相对MLP的降幅（%）';head='（b）T+相对MLP的误差降幅（%）';labels={'2w9y_A':(-6,2,'r'),'1puc_A':(6,3,'l'),'7rsa_A':(-5,4,'r')}
        line(x,top-13,head,9.26,bold=True);px=lambda v:left+(xr-left)*(v-xmin)/(xmax-xmin);py=lambda v:bottom-(v-ymin)*ht/(ymax-ymin)
        for yy in ty:
            ln(left,py(yy),xr,py(yy),grid if yy else iron,.42 if yy else .6,[2,2] if not yy else None);put(left-6,py(yy)+2.7,fmt(yy,0),'R',8.5,'r',gray)
        for xx in tx:
            if xx==0 and j:ln(px(xx),top,px(xx),bottom,iron,.5,[2,2])
            ln(px(xx),bottom,px(xx),bottom+2,gray,.5);put(px(xx),bottom+12,fmt(xx,0),'R',8.6,'c',gray)
        ln(left,top,left,bottom,iron);ln(left,bottom,xr,bottom,iron)
        for k,u,v in values:
            xx,yy=px(u),py(v);dot(xx,yy,2.35,accent if k in NEW else white,accent)
            if k in labels:
                dx,dy,al=labels[k];put(xx+dx,yy+dy,k[:4].upper(),'R',8.2,al,iron)
        line((left+xr)/2,bottom+27,lab,9.0,'c',ink=gray)
    return top+ht+27

def p2():
    start(2,'拆窗偏差、有效样本与跨轨迹漂移');sec(M,71,'3','随机拆窗把外推变成了插值')
    y=wide(95,'我们故意构造一个有泄漏的对照。对96条轨迹，分别在后半段固定{2 490}个测试起点。统一使用普通最小二乘回归（OLS）和{2 489}个训练窗口，只改变训练窗口的来源。随机交错取样时，99.76%的测试目标帧也出现在训练输入中。这只是诊断性实验，不能当作真实的预测成绩。')
    y=tab(y+26,'表2　相同测试起点下，划分方式与{100 ps}预测误差（全部32项）',[(3,'训练窗口来源','l'),(182,'与测试段的关系','l'),(398,'OLS（Å）','r'),(482,'12帧均值（Å）','r')],[[a,b,f(S['all']['demo_'+k]),f(S['all']['demo_Mean12'])] for a,b,k in [('同轨迹，后半段随机抽取','训练与测试窗口交错','random'),('同轨迹，前半段随机抽取','中间排除21个起点，无共享帧','past'),('另两条轨迹，分别拟合后计分','时间索引与随机交错组一致','other')]],9.3,17.4)
    y=wide(y+24,'同一模型在三种划分下从优于均值变成落后。交错组与另两组的区别还包括时间分布或轨迹差异，所以不能把整个误差差距都归因于泄漏。')
    sec(M,y+28,'4','相邻窗口不是独立重复')
    y=wide(y+50,'每条轨迹能切出{9 979}个窗口，不能据此认定有近万次独立观测。对每个起点计算MLP与12帧均值的绝对误差之差，其一阶自相关系数的中位数为0.49。我们按连续时间块估计均值的标准误[3]。块长为0.5、2和{5 ns}时，分块标准误与独立窗口算法之比的中位数分别为1.96、2.21和2.56。按{2 ns}分块时，保留的{9 800}个起点仅相当于约{2 006}个独立观测。这个数依赖指标与块长，不是训练样本量的精确估计。')
    sec(M,y+28,'5','线性模型在训练集取胜，为什么换轨迹就输？')
    y=wide(y+50,'将过去11帧各自减去当前帧，差值求和后除以12，再加当前值，就得到12帧均值。含截距的OLS可以精确表示它。主要组中，OLS训练均方误差为{0.22706 Å²}，低于均值的{0.25904 Å²}；换轨迹后，前者升至{0.30790 Å²}，后者仍为{0.25904 Å²}。用训练时的评分标准仍会发生反转，不能只归因于用均方误差训练、用MAE评测。')
    y=scat(y+43);caption(y+20,'图1　轨迹均值差与线性误差，以及两种方法相对MLP的降幅（{100 ps}）')
    y=small(y+37,'实心点为主要组，空心点为前期组。图a横轴为三项距离均值差各除以训练标准差后取均方根，再平均六折。图b两轴共享MLP分母，改用绝对误差差值时，合并组的相关几乎消失，详见附录。')
    y=wide(y+22,'主要组中，轨迹均值差与OLS相对均值的误差增幅呈正相关（Spearman {ρ = 0.91}）。从回归输入中删去三个当前绝对距离、只保留历史差值，测试MAE从0.36725降到{0.33423 Å}，24项均优于均值。这提示完整OLS可能依赖训练轨迹特有的平均距离。')
    bottom(y)

def p3():
    start(3,'纳秒级预测与未见蛋白测试');sec(M,71,'6','从同一蛋白的另一条轨迹，到未见蛋白')
    sub(M,100,'6.1','两种测试任务')
    y=wide(123,'为考察更长的预测时距，我们对每条轨迹固定{9 000}个起点，同时预测0.1、1和{5 ns}后的距离。每次只利用起点及以前的观测，不递推生成中间帧。神经网络改为预测相对12帧均值的残差；起点和目标均与原实验不同，不能把两次{100 ps}结果之差当成模型改进。')
    y=wide(y+20,'{s:跨轨迹。}每项用两条轨迹拟合，第三条测试，轮换三次。经典模型包括直接多步向量自回归（VAR）、独立通道的线性过阻尼Langevin模型（OU）、基于二次特征的Koopman近似（EDMD）[4]和32状态马尔可夫模型（MSM）[5]。后三者只读当前三维距离，预测条件均值。')
    y=wide(y+20,'{s:跨蛋白。}把32项分为四组，每折16项训练、8项验证、8项测试。一个条目的三条轨迹始终在同一组。不同组间没有相同的UniProt登录号，已知CATH拓扑相同的条目不拆分。4项缺少拓扑标注；不能据此声称完全排除了同源关系。测试蛋白的全轨迹统计量不用于标准化或调参。')
    models=[('Hold','保持当前值','1帧'),('OU','OU','1帧'),('EDMD','EDMD','1帧'),('MSM','MSM','1帧'),('A','12帧均值','12帧'),('VAR','VAR','12帧'),('DVAR','仅差值VAR','12帧'),('M','MLP','12帧'),('P','T+','12帧'),('Long','单一窗口均值','选宽'),('Mix','九尺度加权','501帧')]
    rows=[]
    for code,label,inp in models:
        getv=lambda g,h:R.get((g,h,code,'A'));vals=[f(getv(g,h)['error']) if getv(g,h) else '—' for g in ('local','transfer') for h in H];rows.append([label,inp]+vals)
    ty=y+27;caption(ty,'表3　同一批起点下的纳秒级预测误差（全部32项，MAE，Å）')
    ln(M,ty+10,right,ty+10,black,.9);line(M+193,ty+25,'跨轨迹：同蛋白另一次模拟',9.44,'c',True);line(M+390,ty+25,'跨蛋白：测试条目未参与训练',9.44,'c',True)
    ln(M+100,ty+32,M+285,ty+32,iron,.52);ln(M+298,ty+32,right,ty+32,iron,.52)
    xs=[3,94,157,219,281,355,417,481];ty+=46
    for j,s in enumerate(['方法','历史','{0.1 ns}','{1 ns}','{5 ns}','{0.1 ns}','{1 ns}','{5 ns}']):line(M+xs[j],ty,s,9.3,'l' if not j else 'r',True)
    ln(M,ty+6,right,ty+6,black,.45);ty+=3
    for i,row in enumerate(rows):
        if i in [4,9]:ln(M,ty+5.7,right,ty+5.7,iron,.43);ty+=2
        ty+=18.2
        for j,v in enumerate(row):line(M+xs[j],ty,v,9.38,'l' if not j else 'r',bold=False)
    ln(M,ty+7,right,ty+7,black,.9)
    y=small(ty+25,'注：选宽指在九种候选中按时距选一个窗口，跨轨迹用两条训练轨迹，跨蛋白用验证条目。“—”表示未拟合。OU、EDMD和MSM按每个蛋白自己的距离分布建模，未假定不同蛋白共享状态空间。表中结果只评价给定实现的点预测，不检验动力学时间尺度或转移概率是否准确。')
    sub(M,y+27,'6.2','历史长度和模型类型必须分开比较')
    y=wide(y+49,'在{1 ns}时，跨轨迹T+的MAE低于12帧均值，换到未见蛋白则略高。固定12帧输入后，跨蛋白MLP和T+相对均值的平均降幅分别为−0.54%和−0.39%。这两个结果只适用于本次训练设置。两种测试的训练数据和选择规则不同，不能把它们相减当作纯粹的迁移代价。')
    y=wide(y+19,'表中最后两行能读取更长的历史。在{1 ns}的跨蛋白测试中，按验证误差选单一窗口，四折分别选中100、200、50和200帧，相对12帧均值的误差降幅为3.49%。九尺度加权相对选宽基线再降低4.04%，在31项胜出。若不拟合权重，只把不同时间尺度的均值放在一起，能保留多少收益？')
    bottom(y)

def pairedplot(top):
    # Each point is the entry-level gain. Three bands share the same deterministic transform.
    rows=read('matched_by_entry.csv');x0=M+62;x1=M+346;xs=lambda z:x0+(x1-x0)*(z+4)/11.5
    for a in [-4,-2,0,2,4,6]:
        ln(xs(a),top,xs(a),top+105,iron if not a else grid,.65 if not a else .42,[2,2] if not a else None);put(xs(a),top+117,fmt(a,0),'R',8.8,'c',gray)
    line(x0,top-9,'各条目相对等权平均的误差降幅（%）',9.1,bold=True);line(right-3,top-9,'均值与95%区间（%）',9.1,'r',True)
    for j,h in enumerate(H):
        yy=top+16+j*35;r=T['mae',h,'Mix','Equal'];v=[(100*(1-float(z['Mix'])/float(z['Equal'])),z['id']) for z in rows if z['mode']=='mae' and int(z['ps'])==h];placed=[]
        put(M+39,yy+2.5,['0.1 ns','1 ns','5 ns'][j],'R',10.1,'r')
        for z,k in sorted(v):
            xx=xs(z)
            for dy in [0,4,-4,8,-8,12,-12,16,-16,20,-20]:
                if not any((xx-x)**2+(dy-y)**2<14.5 for x,y in placed):break
            placed.append((xx,dy));dot(xx,yy+dy,1.69,accent)
        assert max(abs(q[1]) for q in placed)<=16
        text=sg(r['gain'])+'  ['+fmt(r['lo'])+', '+fmt(r['hi'])+']';put(right-3,yy+3,text,'R',10.05,'r')
    return top+117

def refs(y):
    put(M,y,'参考文献','Hei',11.45)
    ls=[(['Hewamalage H, Ackermann K, Bergmeir C. Forecast evaluation for data scientists: common pitfalls and best','practices. Data Mining and Knowledge Discovery, 2023, 37: 788-832. doi:10.1007/s10618-022-00894-5.'],'10.1007/s10618-022-00894-5'),
    (['Vander Meersche Y, Cretin G, Gheeraert A, et al. ATLAS: protein flexibility description from atomistic molecular','dynamics simulations. Nucleic Acids Research, 2024, 52(D1): D384-D392. doi:10.1093/nar/gkad1084.'],'10.1093/nar/gkad1084'),
    (['Flyvbjerg H, Petersen H G. Error estimates on averages of correlated data. Journal of Chemical Physics, 1989,','91(1): 461-466. doi:10.1063/1.457480.'],'10.1063/1.457480'),
    (['Williams M O, Kevrekidis I G, Rowley C W. A data-driven approximation of the Koopman operator: extending','dynamic mode decomposition. Journal of Nonlinear Science, 2015, 25: 1307-1346. doi:10.1007/s00332-015-9258-5.'],'10.1007/s00332-015-9258-5'),
    (['Prinz J H, Wu H, Sarich M, et al. Markov models of molecular kinetics: generation and validation. Journal of','Chemical Physics, 2011, 134: 174105. doi:10.1063/1.3565032.'],'10.1063/1.3565032'),
    (['Vaswani A, Shazeer N, Parmar N, et al. Attention is all you need. Advances in Neural Information Processing','Systems, 2017, 30: 5998-6008. arXiv:1706.03762.'],'https://papers.nips.cc/paper/7181-attention-is-all-you-need')]
    t=y+20
    for i,(lines,u) in enumerate(ls):t=ref(t,i+1,lines,u if u.startswith('http') else 'https://doi.org/'+u)
    return t-14

def p4():
    start(4,'匹配历史信息后的跨蛋白结果与结论');sec(M,71,'7','预测未见蛋白时，学习权重能多降低多少误差？')
    y=wide(95,'在每个起点，分别对最近1、3、6、12、24、50、100、200和501帧取均值，最长覆盖过去{5 ns}。等权法对九个均值再取平均；加权法在训练蛋白上按最小二乘拟合非负、总和为1的九个权重，每个时距各用一组，三个距离共享。等权法和读取相同信息的网络是看到表3后追加的探索性对照。')
    y=pairedplot(y+39);caption(y+21,'图2　跨蛋白测试中，九尺度加权相对等权平均的逐条目增益')
    y=small(y+38,'每点代表一个条目，纵向错开仅为避免遮挡。正值表示学习权重更好。右列为32项的平均配对降幅及按条目重采样的区间。三个时距的胜出数依次为12、31和32项。')
    y=wide(y+23,'预测{1 ns}后的距离时，12帧均值、九尺度等权和加权的MAE分别为0.43095、0.40273和{0.39876 Å}。相对12帧均值，等权已降低6.39%，加权降低7.45%。加权法在32项上均胜过12帧均值；相对等权法再降低1.14%，四折均改善。仅用前四种短窗口拟合权重，相对12帧均值只改善0.01%。到{5 ns}时，加权相对等权的优势升至3.16%，但在{0.1 ns}时没有稳定优势。')
    y=wide(y+19,'输入相同的九个尺度，在{1 ns}时，MLP与T+的MAE分别为0.40021和{0.40191 Å}。相对加权法，MLP平均降幅为−0.06%（区间−0.35%至0.20%），T+为−0.64%（−0.90%至−0.39%）。对这批条目，延长可见历史比换用复杂网络带来的差异更大。')
    sec(M,y+28,'8','讨论与局限')
    y=wide(y+50,'这项评测给出三条可检验的要求：按实际使用单位留出完整轨迹或完整蛋白；在相同历史跨度上比较移动平均和可学习模型；按条目汇总不确定性，并检查窗口相关性。我们用手工选取的32个条目反复比较方法，四折的训练集有重叠。重采样不包含重新训练的不确定性，也没有校正多重比较。未见条目不等于独立外部验证，距离预测也不能证明能识别构象转变。')
    ln(M,y+15,right,y+15,rule,.5);y=refs(y+36);bottom(y)

def p5():
    start(5,'附录：复核、敏感性分析与复现细节');put(M,73,'附录　复核与敏感性分析','Hei',14.6)
    sub(M,104,'A.1','增加一条训练轨迹后，架构差距缩小')
    y=wide(126,'回到原始{100 ps}任务，在主要组的每项中，用两条轨迹训练，第三条整条留出。用训练侧两条轨迹互换训练与验证角色的历史验证曲线，取平均MAE最低的轮次，按原更新步数在合并数据上重训。该方案同时改变了数据和选轮方式，不能把差异全部归因于样本数。')
    rows=[]
    for code,name in [('OLS','完整OLS'),('Diff','只用差值的OLS'),('M','MLP'),('P','T+')]:
        a=short[code+('1' if code in ('OLS','Diff') else '')+'_A'];b=short[code+'2_A'];rows.append([name,f(a['error']),f(b['error']),sg(a['gain']),sg(b['gain']),f"{b['wins']}/24"])
    y=tab(y+26,'表A1　训练轨迹条数与主要组测试误差（12帧均值为{0.34315 Å}）',[(2,'模型','l'),(152,'一条（Å）','r'),(228,'两条（Å）','r'),(318,'一条降幅（%）','r'),(410,'两条降幅（%）','r'),(481,'两条胜数','r')],rows,9.38,16.8)
    y=small(y+17,'降幅和胜数均以12帧均值为参照。T+相对MLP的降幅从−1.20%变为−0.06%（−0.25%至0.14%）。这不能证明两者等效，也不支持把原先的排名推广到所有自注意力模型。')
    sub(M,y+28,'A.2','图1中的相关性是否稳健？')
    y=wide(y+50,'合并32项后，图1b两轴的Pearson相关为−0.56（−0.77至−0.24），Spearman相关为−0.57。只看主要组，前者为−0.28（−0.58至0.01）；去掉提出假设时点名的1PUC、7RSA、2W9Y、1CUO和3CYI后，余下27项为−0.27。改用不同测试轨迹分别计算两轴，六种配对的相关均值为−0.36；把两轴改为以Å计的误差差值，合并组相关仅−0.01。')
    y=wide(y+19,'主要组单轨迹训练时，T+的训练MAE低于MLP（0.32454对0.32688），测试时反而较高（0.34360对0.33864）。T+预测越出各通道过去12帧范围的比例为4.72%，MLP为2.36%，真值为30.26%。这与外推较多相符，但越界不一定错误，相关性也不能证明过拟合。')
    sub(M,y+28,'A.3','实现、对照与独立复算')
    y=wide(y+50,'原模型以当前值及11个相对当前的历史差值为输入，同时预测10、50和{100 ps}位移。MLP为36、46、65、9维的全连接网络，隐层采用SiLU激活。T+为两层、两头、宽度16的自注意力网络[6]，用正弦位置编码。训练用AdamW和均方误差，按三个种子的平均预测计分。标准化参数只从训练数据估计。')
    y=wide(y+19,'纳秒实验中，跨轨迹网络固定训练6轮；跨蛋白每10个起点取1个用于训练和验证，测试仍用全部起点。在0.001和0.003两个初始学习率下分别检查第3、6、12轮，由验证组整体MAE选取。九尺度网络读入各尺度相对当前帧的差值，不读当前绝对距离。稀疏复核每条轨迹只取9个不重叠起点，{1 ns}时加权相对等权仍改善0.81%（0.31%至1.29%）。')
    y=wide(y+19,'表3中的OU对每个时距单独拟合截断到0至1的回归系数，不假定三个预测时距共用同一弛豫率。EDMD使用标准化距离的一次项、二次项与常数。MSM按训练距离向量聚类，直接估计各时距的转移频率，用目标状态中心的条件期望作预测。未验证马尔可夫性，不能据此评价模型的动力学保真度。')
    y=wide(y+19,'原模型在A100上训练，追加实验在本地CPU上运行。用NumPy独立复算新增的{1 224}组入选权重，分数差异小于{0.000001 Å}。数据划分、逐项结果、权重和复现脚本随文提供。')
    y=small(y+24,'数据来源：Vander Meersche等[2]的ATLAS公开模拟，按{CC BY-NC 4.0}许可使用。本文提取三段中心距离并重新分析；研究未公开预注册，未经同行评议，不代表数据提供者的结论。')
    for z,x,yy,x2,v,font,sz in pieces:
        if z==5 and v=='CC BY-NC 4.0':C.linkURL('https://creativecommons.org/licenses/by-nc/4.0/',(x,L-yy-1,x2,L-yy+sz),relative=0,thickness=0)
    bottom(y)

if __name__=='__main__':
    p1();p2();p3();p4();p5();print('missing',missing,'edge',bad[:10]);C.save()
    Path('tmp/pdfs/positions.json').write_text(json.dumps(pieces,ensure_ascii=False))
