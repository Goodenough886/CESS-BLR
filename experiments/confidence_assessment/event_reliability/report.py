"""Render the Chinese research note from local summaries. Run with a Windows Python with reportlab, pandas and pymupdf."""
from pathlib import Path
import pandas as pd,os,sys,math
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
import pymupdf as fitz
B=Path(__file__).resolve().parent
DEST=Path(sys.argv[1]) if len(sys.argv)>1 else B/'rendered'
DEST.mkdir(exist_ok=True,parents=True)
F=DEST/'CESS_BLR_事件置信度与减除控制.pdf'
def read(n):return pd.read_csv(B/'out'/(n+'.csv'))
for k,f in [('R','msyh.ttc'),('B','msyhbd.ttc'),('L','arial.ttf'),('H','arialbd.ttf')]:
    pm.registerFont(TTFont(k,str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/f),subfontIndex=0))
W,H=A4;X=39;U=W-2*X
ink='#142F42';mut='#455F70';teal='#006F69';orange='#AD4D2D';blue='#215D92';line='#D9E3E6';pale='#F2F6F8';wash='#E7F5F0'
c=Canvas(str(F),pagesize=A4,pageCompression=1)
c.setTitle('CESS-BLR | 事件置信度、补检与减除控制');c.setAuthor('EEG 信号处理实验记录')
def text(x,y,t,size=10,col=ink,f='R',align='l',fit=None):
    t=str(t)
    if fit:size=min(size,fit/max(1,pm.stringWidth(t,f,size))*size)
    c.setFont(f,size);c.setFillColor(HexColor(col))
    getattr(c,{'l':'drawString','r':'drawRightString','c':'drawCentredString'}[align])(x,H-y,t)
def rect(x,y,w,h,col):
    c.setFillColor(HexColor(col));c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def rule(y,x=X,w=U,col=line,h=.65):
    rect(x,y,w,h,col)
def wrap(s,w,fs=10.35,font='R'):
    import re
    a=[];row=''
    for part in re.findall(r'[A-Za-z0-9_./±%µσσ0-9–−=+×-]+|.',s):
        if row and pm.stringWidth(row+part,font,fs)>w and part not in '。，；、）》」%：':
            a.append(row.rstrip());row=''
        row+=part if row else part.lstrip()
    if row:a.append(row.rstrip())
    return a
def para(y,s,fs=10.35,col=mut,width=U,x=X,lead=16.7,font='R'):
    for t in wrap(s,width,fs,font):
        text(x,y,t,fs,col,font);y+=lead
    return y
def page(i,tag,title,desc):
    global num
    num=i;c.bookmarkPage('pg'+str(i));c.addOutlineEntry(title,'pg'+str(i))
    rect(X,28,4,12,teal)
    text(X+11,38,'CESS-BLR    /    EEG SIGNAL PROCESSING',9.4,teal,'H')
    text(W-X,38,'研究记录     2026.12.19     /     '+tag,9,mut,'B','r')
    rule(53);text(X,89,title,22,ink,'B',fit=U)
    return para(115,desc,10.7,mut,lead=17.5)+8
def sub(y,s):
    text(X,y+10,s,12.35,teal,'B')
    return y+30
def note(y,t,s,warn=False):
    lines=wrap(s,U-28,10.05)
    h=34+15.6*len(lines)
    rect(X,y,U,h,'#FCF2EC' if warn else wash);rect(X,y,3,h,orange if warn else teal)
    text(X+13,y+17,t,10.6,orange if warn else teal,'B')
    for j,a in enumerate(lines):text(X+13,y+34+15.6*j,a,10.05,ink)
    return y+h+17
def table(y,head,data,widths,focus=(),row=24,fs=9.5):
    ww=[U*i/sum(widths) for i in widths]
    for j,r in enumerate([head]+data):
        hot=(j-1 in focus and j)
        if not j or hot or j%2==0:rect(X,y,U,row,ink if j==0 else wash if hot else pale)
        x=X
        for k,(a,w) in enumerate(zip(r,ww,strict=True)):
            text(x+w/2,y+row*.5+fs*.36,a,fs,'#FFFFFF' if not j else teal if hot else ink,'B' if hot or j==0 else 'R','c',w-7)
            x+=w
        y+=row
    rule(y);return y+17
def end(y):
    print(num,'used',round(y,1))
    rule(793);text(X,812,'单通道眨眼伪影处理   /   回顾性方法实验',8.8,mut)
    text(W-X,812,f'{num:02d}    /    07',9,teal,'H','r')
    c.showPage()
def label(k):return {'Raw':'未处理','NoP2':'关闭补检','A0':'原版 A0','Full':'V1','Gate':'仅门控','Gain':'仅调强度','P2Only':'仅控补检','Guard':'分级控制','V2':'V2'}[k]
def n(v,d=4):return f'{v:.{d}f}'
g=read('by_group').set_index(['src','ratio','count','method'])
v=read('video_results').set_index(['channel','cohort','method'])
a=read('by_pass').set_index(['channel','cohort','method','pass2'])
models=['A0','NoP2','Full','V2','Guard']
y=page(1,'结果摘要','眨眼事件置信度与分级减除控制','这次在原版 CESS-BLR 后增加事件审查。先判断形态可信程度，再决定补检能否参与校正，最后设置该事件的减除比例。原工程保持不变。')
y=note(y,'适合下一轮验证的方案是分级控制（Guard）','首检证据充足时保留原校正量。补检需要通过同极性参考与形态检查，通过后只写入原校正量的 25%–50%。低可信事件进入审查清单，本事件不写入。')
y=sub(y,'自然眨眼 Fp1  ·  1,372 个可评分标注')
for i,(k,t,b) in enumerate([('130 → 76','未匹配峰数','减少 54 个'),('1,266 → 1,264','匹配标注数','少匹配 2 个'),('0.9147 → 0.9322','合并 F1','提升 0.0174')]):
    xx=X+i*(U+10)/3;ww=(U-20)/3
    rect(xx,y,ww,78,pale);text(xx+11,y+17,t,9.4,mut,'B')
    text(xx+11,y+44,k,16.2,teal,'B',fit=ww-18);text(xx+11,y+64,b,9,ink)
y+=100
y=para(y,'相同数据直接关闭补检的 F1 为 0.9297。分级控制比它多匹配 8 个标注，同时多出 2 个未匹配峰。F1 差值的编号配对重采样 95% 区间为 [−0.0016, 0.0083]，优势尚不确定。')+6
y=sub(y,'单次 6σ 注入  ·  65 个闭眼背景与眼电片段配对')
data=[]
for k in ['Raw','A0','Full','V2','Guard']:
    r=g.loc['R02',6,1,k]
    data.append([label(k),'—' if k=='Raw' else str(int(r.hit))+'/65',n(r.rrmse),n(r.off,2),n(r.low,2),'—' if k=='Raw' else str(int(r.harm))])
y=table(y,['版本','主峰命中','整段 RRMSE','窗外改动 µV','峰内低频误差 µV','劣于原输入'],data,[78,66,83,89,107,73],[4])
y=para(y,'RRMSE 越小越好。分级控制相对 A0 有改善，但与未处理输入的整段误差接近。V1 减少窗外改动最多，同时放大了主峰低频误差。V2 的自然场景 F1 最高，却漏掉了 4 个原本命中的 6σ 主峰。')+8
y=note(y,'论文应保留的限制','分级控制在自然眨眼 Fp1 接受的 23 个补检峰中，仅 8 个匹配标注。引导眨眼与弱注入场景有漏检。现有结果支持降低部分不必要的改动，尚不足以宣称可靠恢复主峰内的真实低频脑电。',True)
y=para(y,'V1 在本轮主试验前固定。V2 和分级控制是在查看前序结果后提出的探索方案。正文和附表按此区分。',9.3)
end(y)

y=page(2,'方法','评分、补检与减除各自怎样工作','输入为经过预处理的单通道 EEG，采样率 200 Hz，验证窗口 30 秒。推理不需要眼电、视频、另一额极通道或训练权重。阈值由开发数据和工程判断确定。')
y=sub(y,'01    给原算法已接受的每个事件打分')
y=para(y,'在 12 Hz 低通波形上取峰前后各 300 ms，按峰的极性对齐。用窗口两端各 80 ms 的中位数连线去趋势。在峰前后 2 s 内排除各事件附近的信号，使用 MAD 估计局部尺度，不足时退回全段尺度。')
y+=2
y=table(y,['证据','权重','计算依据'],[
 ['相对幅值 A','30%','局部与全段归一化峰高，各自限幅后按 6∶4 合成'],
 ['背景稳定性 B','20%','基线两端差值占峰高的比例、局部与全段噪声之比'],
 ['时间尺度 W','15%','半高宽 85–185 ms 满分，外侧线性降低'],
 ['峰形 M','20%','非对称高斯模板相关性、上升和下降两侧拟合度'],
 ['参考一致性 C','15%','同极性首检模板的留一相关、相关性至少 0.80 的票数']
],[100,52,345],row=23)
y=para(y,'Q 为五项加权和，范围 0–1。窗口不完整时乘 0.70。无可用同极性参考时 C 取 0.5。每个参考投票只来自其他非边缘首检峰，补检峰之间不能相互投票。计算细节见 features.py 与 policy.py。',10.05)+6
y=sub(y,'02    分级控制按事件来源设置不同门槛')
y=table(y,['路径','接受或转入审查的条件','额外增益 g'],[
 ['首检','Q < 0.43','0'],
 ['首检','0.43 ≤ Q < 0.58','从 0.50 线性升至 1'],
 ['首检','Q ≥ 0.58','1'],
 ['补检','强参考数量、方向及波形条件全部通过','0.25–0.50'],
 ['补检','有任一项未通过','0']
],[65,282,145],focus=[2,3],row=21)
y=para(y,'补检要求 Q ≥ 0.65，至少两枚同极性高分首检峰（Q ≥ 0.70），至少两票相似形态，留一相关 ≥ 0.88，峰高 ≥ 同向强参考中位数的 25%。若至少两枚反向强参考占强参考总数的 80% 或以上，则转审查。增益在 Q 从 0.65 到 0.90 时线性增加。',10.0,lead=15.5)+6
y=sub(y,'03    在原事件内部按比例写入')
y=para(y,'令原输入为 x，原版输出为 y0，则控制后为 x + g × (y0 − x)。拒绝时 g = 0，原校正全保留时 g = 1。每个事件分别计算，首尾端点与校正窗外保持逐样点一致。',10.1,lead=16)+5
y=para(y,'这是一层事后控制。被拒事件仍可能参与原版的共享模板拟合，本轮没有重估该模板，也没有为原版未发现的眨眼生成新候选。',9.8,orange,lead=15.6)
end(y)
y=page(3,'评分核查','得分能否解释为命中概率','把原算法接受的峰逐一与视频标注匹配，按分数分档。下图按峰计数，表示同档实际匹配比例。每档的分母随场景变化，低分档样本较少。')
y=sub(y,'在 Fp1 上，分数较高的事件更常匹配标注')
z=read('reliability').query("channel==1 & phase=='all'")
for j,k in enumerate(['Natural','Guided']):
    rec=z[z.cohort==k]
    xx=X+j*(U+14)/2;ww=(U-14)/2
    text(xx,y+6,'自然眨眼' if not j else '引导眨眼',10.4,ink,'B')
    for l,r in enumerate(rec.itertuples()):
        yy=y+18+l*23
        t=f'{r.lower:.2f}–{min(r.upper,1):.2f}'
        text(xx,yy+10,t,9.1,mut,'L')
        rect(xx+51,yy,104,11,pale);rect(xx+51,yy,104*r.precision,11,teal if j==0 else blue)
        text(xx+162,yy+10,f'{100*r.precision:.1f}%',9.15,ink,'H')
        text(xx+ww,yy+10,f'{r.tp}/{r.n}',8.75,mut,'L','r')
y+=172
y=para(y,'自然场景中，Q ≥ 0.90 的 1,094 个峰有 1,083 个匹配标注。Q 处在 0.43–0.58 时，自然与引导场景的匹配率分别为 12.5% 和 63.3%。相同分数跨场景不对应相同概率。',10.1)+5
y=sub(y,'按记录者编号留出，分开评估首检与补检')
u=read('calibration');auc=read('rank_auc').set_index(['channel','cohort','phase'])
data=[]
for k,tag in [('Natural','自然'),('Guided','引导')]:
    for ph,m in [('all','全部'),('seed','首检'),('rescue','补检')]:
        p=u[(u.channel==1)&(u.cohort==k)&(u.phase==ph)].set_index('predictor')
        r=p.loc['score'];b=p.loc['stage_bin']
        data.append([tag+' · '+m,int(r.n),n(auc.loc[1,k,ph].auc,3),n(r.mean_pred,3),n(r.observed,3),n(r.brier,3),n(b.brier,3)])
y=table(y,['场景','事件数','AUC','平均 Q','匹配率','原始 Brier','分箱 Brier'],data,[81,62,59,65,65,79,79],focus=[2,5],row=22)
y=para(y,'AUC 衡量正例在排序中高于负例的程度。Brier 分数衡量预测值与 0/1 匹配标签的均方差，越低越好。逐个留出记录者编号，按通道、场景、检测来源以及上图分档，用其他编号的匹配频率估计概率，并加 0.5 个正例和 0.5 个负例作平滑。',10.05,lead=16)+7
y=note(y,'校准仅作诊断，未接入推理','自然补检的 Brier 从 0.346 降到 0.122，引导补检却从 0.243 升到 0.322。分箱校准对稀疏事件不稳定。图表中的 Q 只能称为事件可信度评分，不宜标为眨眼概率。',True)
y=para(y,'自然场景依文件编号合并 VV 和 VR，同一编号不会跨折。数据说明页列 12 人，本地可用文件有 13 个编号，编号与被试对应关系仍需核实。',9.5,mut,lead=15)
end(y)

y=page(4,'视频标注','自然眨眼获益，引导眨眼漏检增加','EEG-EyeBlinks 共 46 份记录。去除标记损坏区，保留长度至少 30 秒的连续区间。按边界留出 600 ms，重叠窗口只由一个窗口计分。每通道共 253 个窗口，1,924 个有效标注。')
y=sub(y,'Fp1 单通道  ·  预测峰和标注在 ±100 ms 内一对一匹配')
data=[]
for co,scene in [('Natural','自然'),('Guided','引导')]:
    for k in models:
        r=v.loc[1,co,k]
        data.append([scene,label(k),int(r.tp),int(r.unmatched),n(r.precision),n(r.recall),n(r.F1),n(r.off_rms,2),n(100*r.attn,1)+'%'])
y=table(y,['场景','版本','匹配','未匹配','精确率','召回率','F1','窗外 RMS','峰峰值降幅'],data,[40,65,45,49,56,56,55,64,70],focus=[4,9],row=21.7,fs=9.25)
y=para(y,'自然条件为观看和阅读，共 1,372 个标注。引导条件有 552 个标注。窗外 RMS 是标注 ±600 ms 之外的改动量（µV）。逐个标注在 ±200 ms 内计算峰峰值降幅后取平均。两项都没有干净真值，不能单独衡量去伪影质量。',9.95,lead=15.7)+6
y=sub(y,'补检峰有多少匹配标注  ·  按检测来源单独核对')
data=[]
for ch,co,scene in [(1,'Natural','自然 Fp1'),(1,'Guided','引导 Fp1'),(2,'Natural','自然 Fp2'),(2,'Guided','引导 Fp2')]:
    def ratio(k):
        t=a.loc[ch,co,k,1]
        return f'{int(t.tp)}/{int(t.accepted)}'
    data.append([scene,ratio('A0'),ratio('Full'),ratio('Guard'),n(a.loc[ch,co,'Guard',1].avg_gain,3),n(v.loc[ch,co,'A0'].F1)+' → '+n(v.loc[ch,co,'Guard'].F1)])
y=table(y,['输入','A0','V1','分级控制','平均 g','整体 F1 变化'],data,[80,60,60,74,62,142],row=22)
y=para(y,'表中分数为匹配数 / 接受数。分级控制与 V2 使用相同补检门槛。Fp1 和 Fp2 每次只用其中一个通道，两者共享标注。原算法执行合并及重拟合，关闭补检后的变化不能直接用表中的补检数量相减得到。',10.0,lead=15.6)+6
y=note(y,'合并 F1 的不确定性','以文件编号成组配对重采样 10,000 次。分级控制相对 A0 的自然 Fp1 差值为 +0.0174，95% 区间 [0.0079, 0.0321]。引导 Fp1 为 −0.0069，区间 [−0.0243, 0.0077]。这些区间未校正探索阶段的方案选择。')
end(y)
y=page(5,'半合成与消融','减少窗外改动，能否同时保住主峰','主实验包含 65 个配对，每对 36 个条件，共 2,340 个输入。以 30 秒闭眼 Fp1 作为 R02 背景，或替换为尺度匹配的筛选背景。叠加真实眼电片段，用注入前背景作重建参考。')
y=sub(y,'R02 单次 6σ 注入  ·  整段误差与峰内误差必须同时报告')
order=['Raw','A0','NoP2','P2Only','Gate','Gain','Full','V2','Guard']
data=[]
for k in order:
    r=g.loc['R02',6,1,k]
    data.append([label(k),int(r.hit) if k!='Raw' else '—',int(r.extra) if k!='Raw' else '—',n(r.rrmse),n(r.off,2),n(r.low,2),int(r.harm) if k!='Raw' else '—'])
y=table(y,['版本','主峰命中','额外峰','整段 RRMSE','窗外改动','峰内低频','劣化对数'],data,[78,62,52,92,70,77,66],focus=[6,8],row=22)
y=para(y,'额外峰指未匹配已知注入的峰，可能包含背景原有生理活动。劣化指重建误差高于未处理输入。窗外为距注入峰超过 600 ms，低频为对完整误差作 0.5–8 Hz 带通后取主峰 ±100 ms 的 RMS，单位均为 µV。',9.9,lead=15.8)+4
y=para(y,'仅控补检、仅门控、仅调强度均对应 V1 的组件。V1 的整段误差改善主要来自减除强度控制。该调节同时增大了峰内低频重建误差。',10.05,lead=16)+8
y=sub(y,'以 24 名眼电供体等权，按供体计算配对差值')
t=read('paired');data=[]
for k in ['Full','Guard']:
    for metric,tag in [('rrmse','整段 RRMSE'),('off','窗外 RMS'),('low','峰内低频 RMSE')]:
        r=t[(t.model==k)&(t.metric==metric)].iloc[0]
        f=4 if metric=='rrmse' else 2
        data.append([label(k),tag,n(r.delta,f),f'[{r.lo:.{f}f}, {r.hi:.{f}f}]',str(int(r.less))+' / '+str(int(r.more)),'< 0.001' if k=='Full' else '探索'])
y=table(y,['版本','指标','差值','95% 区间','降低 / 升高','校正 p'],data,[60,107,62,125,80,60],row=20.5,fs=9.3)
y=para(y,'差值为各版减 A0。供体内先取平均，供体间配对重采样 10,000 次。V1 三项使用精确 Pratt 符号秩检验并作 Holm 校正。分级控制的峰内区间跨零，不能据此认定非劣效。',9.75,lead=15.4)+6
y=para(y,'上轮固定的 24 例主峰命中且另有额外峰的困难组中，A0、V1、V2、分级控制分别有 23、16、19、21 例劣于原输入。该组依据原算法结果选出，不能外推总体比例。',9.8,orange,lead=15.6)
end(y)
y=page(6,'压力测试','弱峰、不同背景与脑电保真','弱峰检出、误改控制和脑电保留分别评价。对已检出的峰进行事后控制，只能限制写入行为。弱峰在前端没有成为候选时，这层控制无法补回。')
y=sub(y,'不同参考数量下的 3σ 中心峰命中数')
data=[]
for src,n0,tag in [('R02',1,'闭眼 · 单峰'),('R02',5,'闭眼 · 另有 4 峰'),('Screened',1,'筛选 · 单峰'),('Screened',5,'筛选 · 另有 4 峰')]:
    data.append([tag,int(g.loc[src,3,n0,'A0'].n)]+[int(g.loc[src,3,n0,k].hit) for k in models])
y=table(y,['条件','分母','A0','关闭补检','V1','V2','分级控制'],data,[128,51,52,80,47,47,74],row=21.5)
y=para(y,'另有 4 峰时每对背景有高、低相似度两种形态，130 条来自同一批 65 个配对。以闭眼条件为例，分级控制保留了 10 个命中，比关闭补检多 5 个，但明显低于原版 27 个。',10,lead=15.6)+6
y=sub(y,'单次 6σ 的额外检查  ·  更换背景或峰位')
data=[]
tr=read('generalization').set_index(['src','ratio','count','method'])
for key,label0 in [('R02','闭眼 R02'),('Screened','筛选背景'),('R01','睁眼 R01'),('Reserve','其余筛选背景')]:
    h=g if key in ['R02','Screened'] else tr
    def get(k):return h.loc[key,6,1,k]
    data.append([label0,int(get('A0').n)]+[n(get(k).rrmse) for k in ['Raw','A0','Full','V2','Guard']])
y=table(y,['整段 RRMSE','配对','原输入','A0','V1','V2','分级控制'],data,[107,45,66,65,65,65,77],row=21.5)
y=para(y,'R01 使用相同被试的睁眼记录，另 35 段来自原筛选库未用于本轮主实验的索引。两组改变注入位置和中心片段，供体仍有重用。睁眼背景本身可能含眨眼，原生眨眼被去除也会被计为偏离背景。',9.85,lead=15.5)+6
y=sub(y,'ERP CORE  ·  22 名符合分组要求的参与者')
e=read('erp_results').set_index(['channel','method'])
data=[]
for k in ['Raw','A0','Full','V2','Guard']:
    data.append([label(k)]+[n(e.loc[ch,k][m],2) for ch in ['Fz','Pz'] for m in ['target','low_change']])
y=table(y,['版本','Fz 目标误差','Fz 低眼电改动','Pz 目标误差','Pz 低眼电改动'],data,[72,99,108,99,108],row=20.5,focus=[4])
y=para(y,'按眼电峰峰值 100 µV 分层。目标误差为高眼电目标均值与低眼电目标参考的 RMS 差。低眼电改动为低眼电试次处理前后的 RMS 差，单位均为 µV。分级控制对低眼电段修改更少，但 Fz 目标误差升高。',9.75,lead=15.3)+4
y=para(y,'正负 P3 探针在全部 65 例 6σ 单峰上的投影增益中位数为 A0 −0.063、分级控制 −0.144，理想值为 1。分级控制在 7 例发生正负扰动命中切换。探针结果不支持主峰内 P3 得到可靠保留。',9.7,orange,lead=15.3)
end(y)

y=page(7,'文献与复核','方法从哪里来，证据到哪里为止','下列研究提供了设计依据。五项权重、阈值和分段增益都在本项目中设定，没有直接沿用论文的性能数字。点击蓝色题名可打开来源。')
refs=[
('Kleifges et al.  ·  BLINKER  ·  Frontiers in Neuroscience, 2017','https://doi.org/10.3389/fnins.2017.00012','原文用两侧斜坡拟合和背景对比描述眨眼。本实验改为局部去趋势、两侧拟合度和高斯峰形组合。'),
('Agarwal & Sivakumar  ·  Blink  ·  Allerton, 2019','https://gnan.ece.gatech.edu/archive/agarwal-blink.pdf','个体模板与背景形态可能相似。本实验限制参考来源，单独记录同向票数和相对峰高。'),
('Valderrama et al.  ·  ITMS  ·  Journal of Neural Engineering, 2018','https://doi.org/10.1088/1741-2552/aa8d95','借鉴单通道事件检测、模板构建与减除分步验证的思路。这里沿用 CESS-BLR 的原始伪影估计。'),
('Marques Abramov et al.  ·  FilterBlink  ·  PLOS ONE, 2024','https://doi.org/10.1371/journal.pone.0305902','借鉴局部相关性达到要求才执行减除的做法。原文用额极通道定位，本实验每次只输入一个通道。'),
('Liu, Chen & Liu  ·  Spectrum magnitude template matching  ·  IEEE Sensors Journal, 2025','https://doi.org/10.1109/JSEN.2025.3578066','核对了本地全文。该文使用训练集频谱模板与距离选模，启发按证据调整处理。这里没有训练模板库。'),
('Geifman & El-Yaniv  ·  Selective Classification  ·  NeurIPS, 2017','https://papers.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html','参考覆盖率与风险的权衡，报告留存比例和未匹配率。未引入原文的理论风险保证。'),
('Guo et al.  ·  On Calibration of Modern Neural Networks  ·  ICML, 2017','https://proceedings.mlr.press/v70/guo17a.html','参考可信度和实际正确率的对照。另用 Brier、分档可靠性与留出评估检验，不对 EEG 算法作温度缩放。')]
for i,(s,url,detail) in enumerate(refs,1):
    text(X,y+5,str(i).zfill(2),10,teal,'H')
    text(X+25,y+5,s,10.25,blue,'H','l',U-27)
    c.linkURL(url,(X+25,H-y-8,W-X,H-y+9),relative=0,thickness=0)
    y=para(y+22,detail,9.6,mut,U-26,X+25,14.8)+11
y=sub(y,'数据来源与实验边界')
y=para(y,'开发部分为 44 个闭眼背景与 16 名眼电供体，和主评估中的 65 个背景、24 名供体无交集。原开发清单只有未注入记录，本轮另行加入人工定位的眼电片段。EEG-EyeBlinks 与主配对在此前实验用过。ERP 验证与注入供体有重用。',9.95,lead=15.7)+5
for j,(t,url) in enumerate([('EEG-EyeBlinks','https://gnan.ece.gatech.edu/eeg-eyeblinks/'),('EEGMMIDB','https://physionet.org/content/eegmmidb/1.0.0/'),('ERP CORE','https://doi.org/10.1016/j.neuroimage.2020.117465'),('BLINK code','https://github.com/meagmohit/BLINK'),('BLINKER code','https://github.com/VisLab/EEG-Blinks')]):
    xx=X+j*U/5;text(xx,y,t,9.65,blue,'H');c.linkURL(url,(xx,H-y-2,xx+85,H-y+10),relative=0,thickness=0)
y+=19
y=note(y,'复核入口','复现包中 protected_events.py 为单通道入口。audit_video.csv 给出各峰得分、分流原因、增益与匹配结果。原始输入、A0、关闭补检共 7,020 个输出与历史哈希一致。原始数据回放和统计复核见 reproduce.py 与 verify_event_reliability.py。')
y=para(y,'投稿前建议固定规则，在未参与过方案调整、具备视频标注的新记录上独立评估。特别报告补检分支的匹配比例、漏检与峰内失真，不将探索版本写为预先指定的主方法。',9.75,mut,lead=15.4)
end(y)
c.save()
out=B/'rendered';out.mkdir(exist_ok=True)
with fitz.open(F) as doc:
    assert len(doc)==7
    for k,p in enumerate(doc):
        p.get_pixmap(matrix=fitz.Matrix(1.08,1.08),alpha=False).save(out/f'p{k+1}.png')
        assert len(p.get_text())>440
    print('links',sum(len(p.get_links()) for p in doc))
