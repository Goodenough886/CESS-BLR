"""Typeset the bilingual research report. Reads only summary tables. Requires Windows fonts, pandas, ReportLab and PyMuPDF."""
import os,sys
from pathlib import Path
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.utils import simpleSplit
import pymupdf as fitz
B=Path(__file__).resolve().parent
D=Path(sys.argv[1]) if len(sys.argv)>1 else B/'rendered'
D.mkdir(exist_ok=True,parents=True)
tmp=B/'rendered';tmp.mkdir(exist_ok=True)
for k,f in [('R','msyh.ttc'),('B','msyhbd.ttc'),('T','times.ttf'),('TB','timesbd.ttf'),('A','arial.ttf'),('AB','arialbd.ttf')]:
    pm.registerFont(TTFont(k,str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/f),subfontIndex=0))
def read(name):return pd.read_csv(B/'out'/(name+'.csv'))
def select(name,s='R02'):return read(name).query('src==@s').set_index('method')
M=select('donor_means');S=select('donor_means','Screened')
E=read('erp_means').set_index(['channel','method'])
V=read('video_means').set_index(['cohort','method'])
T=read('tests').set_index(['endpoint','contrast'])
tr=read('trace').query("src=='R02' and ratio==6").set_index('count')
X=read('by_count').query("src=='R02' and ratio==6").set_index(['count','method'])
Z=read('scale_summary').query("src=='R02'").set_index(['ratio','count','method'])
Q=read('probe_pooled').set_index(['ratio','count','method'])
VS=read('scale_video_means').set_index(['cohort','method'])
A=['A'+str(k) for k in range(10)]
names=['完整算法','去共享模板','模板含当前事件','去两侧预测','同时去模板与预测','去拟合与校正带限','去局部增益','去能量拒绝','放宽校正范围','去二次补检']
EN=['Full model','No shared template','Include current event','No flank prediction','Remove both A1 and A3 terms','No fit or correction band limit','No local gain','No energy guard','Extended slow subtraction','No second detection pass']
W=595;H=842;L=38;R=557;MID=(L+R)/2
ink='#132F43';mut='#465F72';teal='#00685E';gold='#A6451E';lite='#E4F3F0';edge='#CBD9E2';cream='#FCF1E9'
def val(v,d=2):return f'{v:.{d}f}'.replace('-','−')
def pct(v):return f'{v*100:.1f}%'
def prob(v):return '<0.001' if v<.001 else val(v,3)
def rect(x,t,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-t-h,w,h,fill=1,stroke=0)
def line(x,t,x2,t2,col=edge,w=.65):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(x,H-t,x2,H-t2)
def dot(x,y,col=teal,r=3):
    c.setFillColor(HexColor(col));c.circle(x,H-y,r,fill=1,stroke=0)
def txt(x,y,t,sz=10,col=ink,font='R',align='left',lim=519):
    t=str(t)
    width=pm.stringWidth(t,font,sz)
    if width>lim:
        if width/lim>1.081:print('tight',pg,y,round(lim/width,3),t[:46])
        sz*=lim/width
    c.setFillColor(HexColor(col));c.setFont(font,sz)
    {'left':c.drawString,'center':c.drawCentredString,'right':c.drawRightString}[align](x,H-y,t)
def block(y,lines,sz=10,dy=16,col=mut,x=38,w=519):
    for i,t in enumerate(lines):txt(x,y+dy*i,t,sz,col,lim=w)
def highlight(y,title,body,alert=False):
    color=gold if alert else teal
    rect(L,y,519,37+16*len(body),cream if alert else lite);rect(L,y,3,37+16*len(body),color)
    txt(51,y+19,title,11.1,color,'B',lim=493)
    block(y+38,body,9.8,16,ink,51,493)
def head(y,t):txt(L,y,t,13.5,ink,'B')
def tb(y,width,header,rows,rh=22,sz=9.8,em=(),left=1,eng=False):
    assert sum(width)==519,(pg,sum(width))
    for i,row in enumerate([header]+rows):
        assert len(width)==len(row)
        top=y+rh*i;x=L
        if not eng or i in em:rect(x,top,519,rh,ink if not i else lite if i in em else '#F2F6F8' if i%2==0 else '#FFFFFF')
        if eng and not i:line(L,top,R,top,ink)
        for j,(w,t) in enumerate(zip(width,row)):
            ff=('AB' if not i else 'TB' if i in em else 'T') if eng else ('B' if not i or i in em else 'R')
            color='#FFFFFF' if not i and not eng else teal if i in em else ink
            z=sz if i else (8.4 if eng else sz-.35)
            txt(x+5 if j<left else x+w/2,top+rh*.5+.35*z,t,z,color,ff,'left' if j<left else 'center',w-9)
            x+=w
        if not i and eng:line(L,top+rh,R,top+rh)
    line(L,y+(len(rows)+1)*rh,R,y+(len(rows)+1)*rh,ink if eng else edge)
def page(n,title,area,subtitle):
    global pg
    pg=n
    if n>1:c.showPage()
    c.bookmarkPage('sec'+str(n));c.addOutlineEntry(title,'sec'+str(n))
    rect(L,29,20,4,teal);txt(67,35,'CESS-BLR    /    单通道脑电眨眼校正',9.3,teal,'B')
    txt(R,35,'2026.12.19    /    '+area,9,mut,'B','right')
    line(L,46,R,46)
    txt(L,85,title,21.4,ink,'B')
    txt(L,108,subtitle,10.2,mut)
    line(L,796,R,796)
    txt(L,814,'回顾性配对消融    /    原稿严格局部版    /    200 Hz    /    30 秒',8.8,mut)
    txt(R,814,'0'+str(n)+'    /    06',9.4,teal,'B','right')
def start(nm,tit):
    global c,dest
    dest=D/nm
    c=canvas.Canvas(str(dest),pagesize=(W,H),pageCompression=1)
    c.setAuthor('CESS-BLR');c.setTitle(tit)
def finish(tag,n):
    c.save()
    doc=fitz.open(dest);assert len(doc)==n
    for i,p in enumerate(doc):
        t=p.get_text();assert len(t)>350 and '\ufffd' not in t
        p.get_pixmap(matrix=fitz.Matrix(.96,.96),alpha=False).save(tmp/f'{tag}{i+1}.png')
    print(dest.name,n,dest.stat().st_size)
start('CESS_BLR_针对性消融实验.pdf','CESS-BLR 针对性消融实验')
page(1,'哪几个模块真正改善了眨眼校正？','01   核心结果','65 对真实背景与眼电波形   /   24 名眼电供体   /   10 个主版本加 3 个对照   /   真实视频与 ERP 复核')
rect(L,129,519,72,lite)
for x,v,d in [(50,'−22.3%','严格限制后窗外改动减少'),(230,'−14.30 µV','开启补检后主峰低频误差降低'),(425,'+56','自然组未匹配峰增加')]:
    txt(x,162,v,18.1,teal,'B');txt(x,184,d,9.2,ink)
head(231,'局部限制能减少窗外改动，但会留下更多峰内误差')
block(254,['图中横轴为所有注入峰 ±600 ms 之外的改动 RMS，纵轴为中心 ±100 ms 内的低频 RMSE，单位均为 µV。',
'两项指标均以较低为宜。每个点都在相同的闭眼静息背景、中心强度和眨眼数量上计算。'],9.7)
def xy(u,v):return (86+(u-9)/7*440,462-(v-25)/24*159)
for j in [25,30,35,40,45]:
    x,y=xy(9,j);line(x,y,535,y);txt(74,y+3,str(j),8.8,mut,'R','right')
for j in range(9,17):
    x,y=xy(j,25);txt(x,480,str(j),8.6,mut,'R','center')
txt(60,297,'主峰低频误差',9.4,mut,'B')
txt(530,503,'窗外改动',9.4,mut,'B','right')
for key,t,xoff,yoff,col in [('A9','关补检',10,2,gold),('A0','完整算法',-64,-7,teal),('A6','关局部增益',10,-5,mut),('A8','放宽范围',-66,-6,gold)]:
    a=M.loc[key];x,y=xy(a.off,a.low);dot(x,y,col,4.3);txt(x+xoff,y+yoff,t,10,col,'B')
head(541,'建议写入主文的结论')
block(565,['1   与允许窗外慢波扣除的版本相比，完整算法把窗外改动从 15.24 降至 11.84 µV。该结果通过多重校正。',
'2   二次补检降低主峰低频误差，但自然视频 F1 从关闭时的 0.930 降至 0.915。不同任务的收益有差异。',
'3   局部增益降低整段相对误差和窗外改动，同时提高主峰低频误差。报告这两方面可说明参数的取舍。'],9.85,21)
highlight(642,'建议收窄的主张',[
'模板或两侧预测单独删除时，主要指标均未通过 30 项校正。两者同时删除时，主峰低频误差升高，',
'交互检验仍未达到显著水平。当前结果支持描述组合设计，尚不足以断言两模块有协同效应。',
'本次重用既有数据，完整算法及参数均保持原样。统计分析属于回顾性复核。'],True)
block(759,['图和前两项数字按 24 名供体等权汇总。未匹配峰来自自然组视频，仅表示没有在容差内配到相应标注。'],9.25)
page(2,'每次只改变指定的处理步骤','02   对照设计','复用原始检测、波形筛选、区间细化和输出检查   /   每个 30 秒块均核对 A0 与原程序逐点一致')
head(144,'完整算法、九项消融和三项对照')
rows=[
['A0','完整算法','严格局部版，与投稿代码逐采样点比较。'],
['A1','去共享模板','只留当前波形列，去掉共享模板及其导数列。锁定原拟合参数。'],
['A2','取消留一事件','中位模板包括当前事件，仍保留自参考和对齐过程。'],
['A3','去两侧预测','将从伪影估计中扣除的两侧预测项置零。'],
['A4','同时删除两项','在 A1 的基础上关闭两侧预测，构成 2 × 2 对照。'],
['A5','取消带限','移除拟合与校正投影的 12 Hz 限制，保留检测和后续细化。'],
['A6','去局部增益','关闭由 60 ms 能量和背景尺度控制的局部校正增益。'],
['A7','去能量拒绝','允许全部通过形态筛选的事件进入校正。'],
['A8','放宽校正范围','沿用原稿 +Slow，允许向已接受区间外扣除低频分量。'],
['A9','去二次补检','关闭第二遍相关匹配，从第一遍检测重新运行。'],
['C1','保留局部导数','用当前波形及自身导数替换共享形态，仍锁定拟合参数。'],
['C2','沿用旧关模板方式','触发原有回退流程，正则化和维纳增益随之改变。'],
['C8','限制 +Slow 范围','使用与 A8 相同的估计结果，区间外恢复原输入。']]
tb(160,[47,119,353],['版本','实验变化','实际操作'],rows,23.8,9.35,(1,5,11,13),3)
block(515,['锁定拟合参数指沿用 A0 对应事件的岭惩罚值及维纳增益。模板关闭后不触发新的短参考回退。A1 移除',
'与共享模板有关的两列，另用 C1 检查保留局部导数的影响。A8 与 C8 的比较能单独观察放宽写入范围的代价。'],9.6,16)
head(570,'真实波形构造的两类相似度')
block(595,['主背景取自 65 条 EEGMMIDB 闭眼静息 Fp1 记录，另一组取 65 条筛选背景并逐对匹配尺度。眼电来自',
'24 名 ERP CORE 供体。每名供体有 18–130 个可用片段。固定中心片段，按中心附近 455 ms 的波形相关性',
'取最相似和最不相似的各 11 个其他片段。两组平均相关系数为 0.970 和 0.805，后者仍有较高相似性。',
'同一序列内不重复使用眼电片段。两组在配对内共重用 21 个片段，相关条件按配对处理。'],9.65,16)
highlight(670,'强度、时间和独立单位',[
'σ 是注入前背景经 12 Hz 低通后的 MAD / 0.67449。中心取 6σ，其他事件取 7–10σ。位置与强度',
'在形态组间一致。另测 3σ、12σ 及无注入条件。2,340 个输入共用 65 组配对，统计时按供体合并。',
'单次注入只有一种输入。新增参考依次加入，每组中心 ±600 ms 的输入保持完全一致。'])

page(3,'逐项移除后，哪些差异可信？','03   主分析','中心 6σ   /   R02 闭眼静息脑电   /   六种眨眼数量等权   /   24 名眼电供体等权   /   纳入未命中条件')
head(143,'主指标和辅助指标的均值')
rows=[]
for i,k in enumerate(A+['C1','C2','C8','Raw']):
    q=M.loc[k]
    n=names[i] if i<10 else ['保留局部导数','旧关模板路径','裁回局部范围','原始输入'][i-10]
    rows.append([k,n,val(q.rrmse,5),val(q.low,3),val(q.off,3),val(q.center,3),pct(q.hit) if k!='Raw' else '—'])
tb(158,[39,115,78,75,75,79,58],['版本','变化','整段相对误差','峰内低频','窗外改动','峰内宽带','命中率'],rows,20.3,9.4,(1,7,9,10),2)
block(481,['整段相对误差为 RMSE 除以原背景 RMS。峰内取中心 ±100 ms 的重建误差，低频先对全段滤至 0.5–8 Hz。',
'窗外改动取所有注入峰 ±600 ms 外的输出与输入差值 RMS，单位均为 µV。命中指中心 ±100 ms 存在接受峰。',
'每个数量下先平均两种形态，再按数量、同一供体下的各背景、供体逐级等权平均。命中率也采用这一口径。'],9.4,15)
head(545,'效应大小比统计显著更重要')
block(568,['留一事件相对 A2 使整段相对误差减少 0.00070，窗外改动减少 0.023 µV。差异可重复观察到，幅度很小。',
'带限相对 A5 减少窗外改动 0.085 µV。关闭能量拒绝后，2,340 组半合成输入的输出与完整算法完全一致。',
'局部增益相对 A6 减少整段相对误差 0.00930，同时将峰内低频误差提高 1.77 µV，两项均通过校正。'],9.65,18)
highlight(630,'旧版关模板与本轮对照得出的结论有明显差别',[
'旧路径 C2 的低频误差为 35.52 µV。控制岭惩罚和维纳增益后，A1 为 32.14 µV，完整算法为 31.88 µV。',
'因此，不能把旧版差值全部归因于共享模板。保留局部导数的 C1 也未显示大幅变化。'])
block(737,['筛选背景的敏感性分析中，完整算法与关闭两侧预测版本的低频误差分别为 35.54 和 34.42 µV。',
'该方向与 R02 数据相反。不同背景下，两侧预测的效果存在差异。详细结果见 donor_means.csv。'],9.55,15.5)
page(4,'参考越多，检出率就越高吗？','04   补检与背景','中心波形保持不变   /   仅改变周围的眼电事件   /   计数表示注入次数，算法也可能检出原背景中的事件')
head(145,'固定中心 6σ，比较完整算法与关闭二次补检')
counts=[1,2,3,5,8,12]
rows=[]
for j in counts:
    a=X.loc[j,'A0'];b=X.loc[j,'A9'];tt=tr.loc[j]
    rows.append([str(j),pct(a.template),pct(a.hit),pct(b.hit),val(a.low),val(b.low),val(tt.median_scale),val(tt.threshold)])
tb(162,[52,70,65,64,70,69,63,66],['总次数','模板启用','A0 命中','A9 命中','A0 低频','A9 低频','尺度比','幅度阈值'],rows,22.8,9.7,(4,6))
block(343,['每组 65 对背景。单次注入共 65 条，其他数量各 130 条，含两种形态。上表按配对直接求均值，低频误差为 µV。',
'尺度比为检测器估计值与注入前 σ 的比值中位数。幅度阈值也按 σ 表示。两项都随眨眼数上升。'],9.45,15.3)
head(395,'二次补检弥补了高密度条件下的部分漏检')
for rr in [0,.25,.50,.75,1]:
    y=554-119*rr
    line(84,y,542,y);txt(75,y+3,f'{rr:.0%}',8.65,mut,'R','right')
for k,col in [('A0',teal),('A9',gold)]:
    pts=[(98+84*i,554-119*X.loc[n,k].hit) for i,n in enumerate(counts)]
    for p,q in zip(pts,pts[1:]):line(*p,*q,col,1.8)
    for i,(x,y) in enumerate(pts):
        dot(x,y,col,3.1)
        if k=='A0':txt(x,570,str(counts[i]),9.1,mut,'R','center')
dot(354,409,teal);txt(362,412,'A0 完整',9,mut)
dot(427,409,gold);txt(435,412,'A9 关补检',9,mut)
txt(38,416,'中心命中率',9,mut);txt(541,588,'注入次数（分档）',8.8,mut,'R','right')
block(606,['12 次注入时，中心命中 117/130。其中 71 次来自第一遍，另 46 次来自第二遍。5 次时命中 122/130。',
'二次补检改变候选集合，可能连带改变后续拒绝。不同密度下污染总量不同，不宜跨密度直接比较整段误差。'],9.6,15.8)
highlight(661,'事后检查 D1 仅重估一次检测尺度',[
'先排除通过形态筛选的事件及前后 100 ms，用余下数据估计尺度，再完整重跑一次。12 次注入时，',
'中心命中从 117 增至 121，未匹配峰也从 123 增至 154。中心为 3σ、共 5 次时，命中由 27 增至 38。',
'真实自然组 F1 从 0.915 下降到 0.897，引导组从 0.808 下降到 0.753。D1 只作诊断，未替换原算法。'],True)
page(5,'视频与真实任务显示出不同取舍','05   外部复核','视频标注检验事件检测   /   真实任务检验平均波形   /   已知 P3 探针检验主峰内部的局部响应')
head(141,'视频标注与算法接受峰一对一匹配，容差 ±100 ms')
rows=[]
for co,ch in [('Natural','自然'),('Guided','引导')]:
    for k in ['A0','A9','A8','C8']:
        a=V.loc[co,k]
        rows.append([ch,k,str(int(a.tp))+'/'+str(int(a.labels)),str(int(a.unmatched)),str(int(a.soft_tp))+'/'+str(int(a.soft)),val(a.f1,3),val(a.off_pct,2)+'%',val(a.off_rms,2)])
tb(158,[45,45,85,62,68,58,81,75],['任务','版本','命中','未匹配','轻眨命中','F1','窗外改写率','窗外 RMS'],rows,19.6,9.35,(1,5),2)
block(354,['视频窗外为距有效标注超过 600 ms 的样点，RMS 单位为 µV。A8 与 C8 使用相同的慢波估计，仅裁剪区域不同。',
'自然组 A0 比 A9 多命中 10 次，也多 56 个未匹配峰。引导组多命中 16 次，轻眨命中由 10/40 升到 16/40。',
'关闭能量拒绝后，自然与引导组窗外 RMS 分别为 9.51、11.67 µV。这是保留该机制的描述性依据。'],9.4,15.3)
head(424,'22 人高、低眼电目标试次分开评价')
rows=[]
for k in ['Raw','A0','A1','A3','A4','A6','A8','A9']:
    a=E.loc['Fz',k];b=E.loc['Pz',k]
    rows.append([k,val(a.target,3),val(a.low_change,3),val(b.target,3),val(b.low_change,3),val(Q.loc[6,5,k].median_gain,3) if k!='Raw' else '1.000'])
tb(439,[54,90,93,87,96,99],['版本','Fz 目标误差','Fz 低眼电改动','Pz 目标误差','Pz 低眼电改动','独立探针增益'],rows,19.8,9.35,(2,7))
block(638,['前四个指标单位为 µV。Fz、Pz 分开处理，433 个高眼电目标与 447 个低眼电目标分别平均，波形没有共享样点。',
'低眼电试次只能作近似参考。最后一列另取半合成 6σ、共 5 次的 122 个 A0 命中条件，以同一子集比较各版本。'],9.45,15)
highlight(690,'平均波形改善的证据不能代替峰内保护的证据',[
'将 6 名独立于供体的参与者构成的 P3 波形 h 加到或减自同一输入，取完整算法两次输出的半差，',
'在中心 ±100 ms 投影到 h 并按能量归一化。理想为 1，A0 中位数仅 −0.050。该探针只检验一种波形。'],True)
page(6,'配对统计与可复核范围','06   统计附表','双侧 Wilcoxon 符号秩检验   /   Pratt 零差处理   /   精确符号分布   /   30 项 Holm 校正')
head(143,'完整算法减对照的平均差值及校正后 p 值')
rows=[]
for k in A[1:]+['interaction']:
    line1=['交互项' if k=='interaction' else k]
    for met,d in [('rrmse',5),('low',3),('off',3)]:
        a=T.loc[met,k];line1.extend([val(a.delta,d),prob(a.p30)])
    rows.append(line1)
tb(159,[53,92,64,90,64,92,64],['对照','整段差值','校正 p','低频差值','校正 p','窗外差值','校正 p'],rows,22.4,9.6,(4,6,8,9))
block(428,['误差差值为负表示完整算法较低。整段误差无量纲，其余差值为 µV。交互项按 A0 − A1 − A3 + A4 计算。',
'配对平均差的 95% 区间由 24 名供体重抽样 10,000 次获得。区间未作多重校正，见 tests.csv。三个交互项',
'均未通过 Holm 校正。p 值与区间采用不同统计量，是否通过多重检验以表中校正 p 为准。'],9.6,15.7)
head(497,'结论能推广到哪里')
block(523,['•  数据重用。本轮复用既有 65 对记录。形态、背景、数量、探针以及真实任务的次要分析仅供探索。',
'•  区间区别。算法允许写入的范围、视频标注窗口及已知注入窗口是三种定义。窗外改动并不全是误删。',
'•  对照口径。A8 新增慢波扣除，C8 保留该估计并裁回 A0 区域。不能把 A8 所有变化都归因于掩码。',
'•  不独立计数。近似与差异波形复用同一批供体。供体级区间反映当前配对方案下的不确定性。'],9.65,18)
highlight(612,'复核与投稿衔接',[
'原实验 520 条单峰或无注入记录、195 个探针条件、46 个视频记录和 44 个参与者与通道组合已核对。',
'无注入时本轮对全段评价。用原分析的 ±600 ms 排除口径另做核对后，相关数值也一致。',
'新检验单列一个 30 项检验族。原 ERP 与 S14 统计表均保留。英文稿表号衔接 S18，编辑版见复现包。'])
block(731,['建议先在正文报告严格局部校正和局部增益的取舍，再用补检结果解释检测与重建目标之间的差别。',
'跨事件模板和两侧预测可以作为方法设计介绍，单独贡献及其交互作用需保留不确定性。'],9.6,16)
finish('cn',6)
