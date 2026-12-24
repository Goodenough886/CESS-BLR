"""Generate both language PDFs and the editable English text, in the folder supplied on the command line."""
from report import *
import report as b
start('CESS_BLR_Ablation_Supplement.pdf','Targeted ablations of support-restricted blink correction')
doc=[]
def begin(n,title,tag):
    global y
    b.pg=n
    if n>1:b.c.showPage()
    b.c.bookmarkPage('s'+str(n));b.c.addOutlineEntry(title,'s'+str(n))
    txt(L,36,'CESS-BLR    /    SUPPLEMENTARY ANALYSES',8.5,teal,'AB')
    txt(R,36,tag,8.4,mut,'A','right');line(L,45,R,45)
    txt(MID,74,title,17.8,ink,'TB','center')
    line(L,794,R,794)
    txt(L,810,'Support-Restricted Blink Correction in Single-Channel EEG With Cross-Event Templates and Flank Prediction',9,mut,'T')
    txt(R,810,'A'+str(n+2),9,ink,'AB','right')
    doc.append('# '+title+'\n')
    y=95
def para(t,sz=10.6,dy=12.5,pad=7,note=False):
    global y
    doc.append(t+'\n')
    for s in simpleSplit(t,'T',sz,518):
        txt(L,y,s,sz,mut if note else ink,'T');y+=dy
    y+=pad
def sub(t):
    global y
    doc.append('## '+t+'\n')
    txt(L,y,t,12.6,teal,'TB');y+=17
def caption(t,ws,h,rows,em=(),rh=17,left=1):
    global y
    doc.append('### '+t+'\n')
    doc.extend(['| '+' | '.join(h)+' |','| '+' | '.join(['---']*len(h))+' |'])
    for r in rows:doc.append('| '+' | '.join(map(str,r))+' |')
    doc.append('')
    txt(MID,y,t,8.65,ink,'AB','center');y+=7
    rh-=.6
    tb(y,ws,h,rows,rh,10.2,em,left,True);y+=rh*(len(rows)+1)+13
def note(t):para(t,9.45,10.85,7,True)
begin(1,'Contribution of individual correction steps','Module ablations    /    Paired R02 recordings')
sub('F. Fixed inputs and controlled changes')
para('We reused the 65 R02 background and ocular waveform pairs of Table S18. The central event was fixed at six times the pre-injection background scale (6σ). Blocks contained one, two, three, five, eight or twelve events. Additional peaks were set to 7–10σ. We chose the 11 closest and 11 least similar other waveforms from the same donor by Pearson correlation over the central 455 ms. The two sets could overlap. Amplitudes and times were matched between sets. The central ±600 ms of the input remained identical as events were added.')
para('Each variant used the same inputs. A1 retained the normalized local column and removed the shared template and its derivative. A2 included the current event in the median. A3 set the flank term to zero. A4 combined A1 and A3. We retained the original numerical ridge penalty and Wiener gain for the modified regressions. A5 removed the fit and projection band limits while keeping detection and the energy check in their original bands. A8 used the existing +Slow variant. A9 disabled the second detection pass and reran the subsequent steps.')
rows=[]
for k,n in zip(A,EN):
    a=M.loc[k]
    rows.append([k,n,val(a.rrmse,5),val(a.low,3),val(a.off,3),pct(a.hit)])
caption('TABLE S19     MEAN ERRORS AND CENTER HITS ON THE R02 BACKGROUNDS',[37,181,80,79,76,66],['ID','Change','RRMSE','LF RMSE','Off RMS','Hits'],rows,(1,),17.3,2)
note('RRMSE is the full-block RMS error divided by the RMS of the original background. LF RMSE is the central ±100-ms error after 0.5–8 Hz filtering. Off RMS is the output change more than 600 ms from every injected center. Both are in µV. Hits use a ±100-ms tolerance. We averaged shape conditions within counts, counts within pairs and pairs within ocular donors. Each of the 24 donors received equal weight. All missed targets were retained.')
sub('G. Paired contrasts and uncertainty')
rows=[]
for k in A[1:]+['interaction']:
    row=['Interaction' if k=='interaction' else k]
    for m,d in [('rrmse',5),('low',3),('off',3)]:
        a=T.loc[m,k];row.extend([val(a.delta,d),prob(a.p30)])
    rows.append(row)
caption('TABLE S20     PAIRED MEAN DIFFERENCES AND HOLM-ADJUSTED p VALUES',[76,90,53,93,52,95,60],['Contrast','Δ RRMSE','p','Δ LF RMSE','p','Δ Off RMS','p'],rows,(),16.1)
note('Contrasts are A0 minus the indicated variant. The interaction is A0 − A1 − A3 + A4. Two-sided exact signed-rank tests with Pratt handling of zeros were adjusted jointly for 30 comparisons. The retrospective analysis used a separate family from the earlier P3 tests. Donor-level 95% percentile intervals for the means in the companion tables are unadjusted.')
para('Removing both terms increased central LF RMSE by 1.493 µV. Neither individual deletion nor the interaction survived correction on that endpoint. Including the current event increased whole-record RRMSE by 0.00070, a small absolute effect. Local gain reduced off-window change but increased the central low-frequency error.',10.9,13,0)
print('English page 1 bottom',y)
begin(2,'Detection, localization and waveform response','Sensitivity analyses    /    Video and ERP checks')
sub('H. Event count and detection scale')
para('We analyzed detection separately from reconstruction. Across 65 backgrounds, the median ratio of the estimated detection scale to the pre-injection scale increased with event count. For a single event there was one input per pair. For multiple events we pooled the two shape conditions per pair. The number of injected events need not equal the number of detected events in a resting recording.')
rows=[]
for j in counts:
    a=X.loc[j,'A0'];u=X.loc[j,'A9'];t=tr.loc[j]
    rows.append([str(j),str(int(t.n)),val(t.median_scale),pct(a.template),pct(a.hit),pct(u.hit),val(a.low),val(u.low)])
caption('TABLE S21     COUNT SENSITIVITY AT A FIXED 6σ CENTER',[54,50,60,75,65,64,74,77],['Events','Inputs','Scale','Pool on','A0 hits','A9 hits','A0 LF','A9 LF'],rows,(),17.4)
note('Pool on is the fraction of blocks in which the algorithm activated a cross-event template. LF is the central low-frequency RMSE in µV. Rows are descriptive means across pairs, except for the median scale ratio. A0 retained 117 of 130 centers at twelve events, including 46 peaks from the second pass. Repeated conditions do not represent additional participants.')
sub('I. Video labels and disjoint P3 trials')
rows=[]
for k in ['A0','A1','A2','A3','A4','A6','A7','A8','C8','A9']:
    v=V.loc['Natural',k];g=V.loc['Guided',k];e=E.loc['Fz',k]
    rows.append([k,str(int(v.tp)),str(int(v.unmatched)),val(v.f1,3),val(v.off_pct,2)+'%',val(g.f1,3),val(e.target,3),val(e.low_change,3)])
caption('TABLE S22     EVENT MATCHING AND TARGET WAVEFORM AGREEMENT',[40,48,82,67,68,67,74,73],['ID','TP','Unmatched','Natural F1','Off %','Guided F1','Fz RMSE','Fz change'],rows,(1,),16.7)
note('TP, unmatched peaks and percentage of changed samples outside ±600 ms of valid video labels refer to natural blinks. There were 1,372 natural and 552 guided annotations. C8 confines the same +Slow output as A8 to the A0 support. The Fz endpoints in µV use 22 participants, with disjoint high- and low-ocular target sets as in Table S15. Fz change measures low-ocular perturbation.')
para('The second pass added ten net matches and 56 unmatched predictions in the natural tasks. Guided soft-blink hits rose from 10 to 16 of 40. The restricted method reduced changes between annotated events. The wider subtraction gave a smaller mean Fz error and greater low-ocular perturbation. These descriptive results quantify the cost of increased suppression.')
sub('J. Tests of transfer and background sensitivity')
para('For the empirical P3 probe of Section E, the median gain in the 122 A0 hits among 130 five-event inputs at 6σ was −0.050. Group-average agreement therefore cannot establish single-trial recovery. On the matched screened backgrounds, disabling flank prediction reduced LF RMSE from 35.54 to 34.42 µV, reversing the direction observed on R02.')
para('An exploratory rerun used a single scale update after excluding qualified events and 100-ms margins. At 3σ with five events, R02 center hits rose from 27 to 38 of 130, but natural and guided F1 fell to 0.897 and 0.753. This post hoc change was excluded from the main estimator and the 30-test family.',10.9,13,0)
print('English page 2 bottom',y)
finish('en',2)
(tmp/'Ablation_S19_S22.md').write_text('\n'.join(doc),encoding='utf-8')
