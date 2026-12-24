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
F=DEST/'CESS_BLR_补检与减除强度补充分析.pdf'
def read(n):return pd.read_csv(B/'extra'/(n+'.csv'))
for k,f in [('R','msyh.ttc'),('B','msyhbd.ttc'),('L','arial.ttf'),('H','arialbd.ttf')]:
    pm.registerFont(TTFont(k,str(Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'/f),subfontIndex=0))
W,H=A4;X=39;U=W-2*X
ink='#142F42';mut='#455F70';teal='#006F69';orange='#AD4D2D';blue='#215D92';line='#D9E3E6';pale='#F2F6F8';wash='#E7F5F0'
c=Canvas(str(F),pagesize=A4,pageCompression=1)
c.setTitle('CESS-BLR | 补检与减除强度补充分析');c.setAuthor('EEG 信号处理实验记录')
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
    text(W-X,812,f'{num:02d}    /    02',9,teal,'H','r')
    c.showPage()

v=read('pooled').set_index(['channel','task','ms','method'])
t=read('paired_contrasts').set_index(['channel','task','contrast','metric'])
def fmt(x):return f'{x:.4f}'
y=page(1,'补充分析  01','补检能多找回多少眨眼','这次固定原算法已生成的候选、共享模板和估计波形，仅改变哪些事件写入信号。全部规则沿用上一轮，不增加候选、不重新选择阈值。两路额极信号分别运行，共用视频标注。')
y=note(y,'结论  /  补检的收益随通道和任务变化','自然眨眼中，Fp1 加回补检后多匹配 8 个标注，同时多出 15 个未匹配峰。Fp2 则多匹配 37 个标注，多出 10 个未匹配峰。单看自然眨眼的整体 F1，尚不足以确定补检有普遍优势。')
y=sub(y,'固定模板，比较仅写入首检与加回补检')
rows=[]
for ch,task,name in [(1,'Natural','自然 Fp1'),(2,'Natural','自然 Fp2'),(1,'IO','引导 Fp1'),(2,'IO','引导 Fp2')]:
    a=v.loc[ch,task,100,'SeedOnly'];b=v.loc[ch,task,100,'Guard']
    u=t.loc[ch,task,'Guard-SeedOnly','F1']
    rows.append([name,int(b.tp-a.tp),int(b.unmatched-a.unmatched),fmt(a.F1),fmt(b.F1),('≈0' if abs(u.delta)<.00005 else f'{u.delta:+.4f}'),f'[{u.lo:.4f}, {u.hi:.4f}]'])
y=table(y,['任务','新增匹配','新增未匹配','首检 F1','加回 F1','差值','差值 95% 区间'],rows,[80,62,68,62,62,60,123],row=24,fs=9.3)
y=para(y,'首检列仅写入分级控制通过的首检峰，补检仍参与上游估计。加回列将通过审查的补检峰也写入。按 ±100 ms 一对一匹配。按记录编号配对重采样 10,000 次，区间未作多重比较校正。',10.1,lead=16)+7
y=sub(y,'自然眨眼 Fp1 的改善是否集中在少数记录')
rows=[]
for scene,name in [('VV','观看视频'),('VR','阅读'),('Natural','两项合并')]:
    a=v.loc[1,scene,100,'A0'];b=v.loc[1,scene,100,'Guard']
    rows.append([name,int(a.labels),f'{int(a.tp)} → {int(b.tp)}',f'{int(a.unmatched)} → {int(b.unmatched)}',fmt(a.F1),fmt(b.F1)])
y=table(y,['任务','标注数','匹配数','未匹配峰','原版 F1','分级控制 F1'],rows,[77,60,100,90,77,100],focus=[2])
y=para(y,'将同一编号的观看与阅读合并后，13 个编号中有 12 个 F1 提升，1 个不变。每次剔除一个编号，剩余记录的合并 F1 增幅介于 0.0144 与 0.0202。这里按文件编号分组，不能直接写成 13 名独立被试。',10.1,lead=16)+6
y=note(y,'为何和上轮“关闭补检”的结果不同','上轮从源头关闭补检后重新估计模板，自然 Fp1 的 F1 为 0.9297。本次仅在输出时跳过补检写入，F1 为 0.9342。两者回答的问题不同。与这两种对照相比，完整分级控制的 F1 差值区间均跨零。',True)
y=para(y,'沿用 EEG-EyeBlinks 的 46 份记录和既有分窗，共 1,372 个自然标注、552 个引导标注。两个通道共享标签，不能将其合并为两倍样本量。',9.5,lead=14.5)
end(y)
y=page(2,'补充分析  02','分级减除减少了多少额外改动','固定事件和校正窗口，仅比较保留原校正量与分级减除。两组检出数及 F1 相同。')
y=sub(y,'视频标注窗外的改动 RMS  ·  单位 µV')
rows=[]
for ch,task,name in [(1,'Natural','自然 Fp1'),(2,'Natural','自然 Fp2'),(1,'IO','引导 Fp1'),(2,'IO','引导 Fp2')]:
    a=v.loc[ch,task,100,'Hard'];b=v.loc[ch,task,100,'Guard']
    u=t.loc[ch,task,'Guard-Hard','off_rms']
    rows.append([name,f'{a.off_rms:.3f}',f'{b.off_rms:.3f}',f'{u.delta:.3f}',f'[{u.lo:.3f}, {u.hi:.3f}]',f'{a.attenuation:.2%} → {b.attenuation:.2%}'])
y=table(y,['任务','全量','分级','差值','差值 95% 区间','峰峰值降幅变化'],rows,[82,52,54,54,122,126],row=22)
y=para(y,'窗外指远离所有有效标注超过 600 ms 的样点。峰峰值降幅在标注前后各 200 ms 内计算，再按事件平均。分级减除使四种条件的窗外改动均下降，同时峰峰值降幅也有所减小。',10.0,lead=16)+7
y=sub(y,'6σ 单次注入  ·  两种背景各 65 个配对')
g=read('six_sigma_summary').set_index(['src','method'])
rows=[]
for src,name in [('R02','闭眼背景'),('Screened','筛选背景')]:
    for k,m in [('A0','原版'),('Hard','通过后全量'),('Guard','分级减除')]:
        r=g.loc[src,k];rows.append([name,m,int(r.hit),f'{r.rrmse:.4f}',f'{r.off:.3f}',f'{r.low:.2f}'])
y=table(y,['背景','方法','命中','整段 RRMSE','窗外改动 µV','峰内低频误差 µV'],rows,[84,91,48,94,92,110],row=20.5,focus=[2,5])
y=para(y,'峰内低频误差是全段重建误差经 0.5–8 Hz 带通后，在中心 ±100 ms 内计算的 RMS。相对同一批通过事件的全量组，分级减除降低了闭眼背景的整段误差，但两类背景的峰内误差都上升。',10.0,lead=15.7)+6
y=sub(y,'匹配时间容差敏感性  ·  自然眨眼 Fp1')
rows=[]
for k,name in [('A0','原版'),('SeedOnly','仅写入通过的首检'),('Guard','分级控制')]:
    rows.append([name]+[fmt(v.loc[1,'Natural',ms,k].F1) for ms in [50,100,150,200]])
y=table(y,['方法','±50 ms','±100 ms','±150 ms','±200 ms'],rows,[147,90,90,90,90],row=20)
y=note(y,'建议用于论文讨论','分级控制在四个匹配容差下均提高了自然 Fp1 的 F1。保守减除减少了窗外扰动，同时存在主峰残留风险。本轮为既有数据的事后分析，真实脑电保留仍需独立证据。')
end(y)
c.save()
out=B/'extras_preview';out.mkdir(exist_ok=True)
with fitz.open(F) as doc:
    assert len(doc)==2
    for i,p in enumerate(doc):p.get_pixmap(matrix=fitz.Matrix(1.02,1.02),alpha=False).save(out/f'page{i+1}.png')
