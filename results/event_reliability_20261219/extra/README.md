# CESS-BLR 补检与减除强度补充分析

这是基于既有 EEG-EyeBlinks 和半合成配对的事后分析。没有更改候选生成、阈值或原版参数。自然场景含 26 份视频或阅读记录，引导场景含 20 份记录。Fp1 与 Fp2 单独运行，使用相同的视频标注。通道编号 1 和 2 分别对应 Fp1 和 Fp2。按原始文件的数字编号合并观看视频与阅读。不能据此确认有 13 名不同参与者。

## 哪两组可以直接比较

|组别|含义|
|---|---|
|A0|原版 CESS-BLR|
|NoP2|在候选生成阶段关闭二次补检，整个算法重新运行|
|SeedFull|沿用原版估计，只写入通过 Guard 审查的首检峰，使用原校正量|
|SeedOnly|沿用原版估计，只写入通过 Guard 审查的首检峰，使用分级增益|
|Hard|通过 Guard 审查的首检峰与补检峰都写入，保留原校正量|
|Guard|通过 Guard 审查的首检峰与补检峰都写入，使用分级增益|

- Guard 减 SeedOnly 检验补检写入贡献。两者的上游模板和通过的首检峰完全一致。NoP2 重新估计模板，回答的是从源头关闭补检的总效果。
- Guard 减 Hard 检验分级增益。两者接受事件相同，故 F1 相同，重点看标注窗外 RMS、峰峰值降幅以及半合成重建误差。
- VV 是视频观看，VR 是阅读，Natural 合并 VV 与 VR。IO 为引导眨眼。不要重复相加。ms 列是一对一匹配的最大绝对时间差。不同容差的信号处理相同。
- sessions.csv 和 pairs_6sigma.csv 为明细，pooled.csv 为按事件汇总的指标。off_rms 按所有标注前后 600 ms 外的样点合并，单位 µV。attenuation 为逐标注前后各 200 ms 峰峰值降幅的平均数。id.csv 为编号汇总，paired_contrasts.csv 为配对差值、编号重采样 10,000 次的区间及依次排除一个编号后的差值范围。均为探索性比较。
- six_sigma_summary.csv 的 low 为对全段重建误差作 0.5–8 Hz 带通，在峰前后各 100 ms 计算的 RMS。每种背景 65 个原始配对，两种背景共用供体，不能相加当作独立样本。

## 复算

在解压目录运行 python -B summarize_guard_extra.py 便可从归档明细重算汇总。依赖 NumPy、pandas。report_guard_extra.py 可重新绘制本次归档报告，需 Windows 微软雅黑、Arial、PyMuPDF 和 ReportLab，文字为本次数据固定撰写。

使用原始数据时另需 SciPy、PyWavelets。设置 BLINK_DATA 指向含 EEG-VV、EEG-VR 和 EEG-IO 的目录。CESS_EXT_CACHE 指向含 MMIDB 与 ERP 的缓存，JSEN_1A 指向以前工程的筛选库 1A.mat。先在副本中运行 python -B check_guard_extra.py 重算明细，再执行汇总脚本。若同一目录有前一版复现包的 out 数据，程序还会检查 A0、NoP2、Guard 的 390 个输出哈希以及 276 行视频指标。原始信号、1A.mat 不随附。

## Manuscript note

With upstream estimates fixed, restoring accepted second-pass corrections added 8 matched and 15 unmatched detections at Fp1, compared with 37 matched and 10 unmatched detections at Fp2 in the same natural-blink recordings. Both paired intervals for the change in pooled F1 included zero. At fixed event support, gain modulation reduced out-of-window RMS at Fp1 from 8.01 to 7.63 µV during natural blinking. Central low-frequency RMSE increased in both single-blink injection sets. These post hoc observations support a trade-off between reduced off-event modification and residual peak error.
