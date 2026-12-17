# 聚合层数实验训练开头波动分析

本目录只保留本实验四组（含基线）的数据和分析元数据。
前三个业务指标为成功率、EV平均等待及总净收益；局部回报另外记录。

以首次PPO更新前8轮为参照，业务指标IQR越界episode并集均为{1,6}；
以首个完整40轮窗口为参照，四组均没有业务指标IQR越界点。
它们属于有效场景波动，不能当作损坏的数据。

当前对比图的业务曲线采用rolling(40,min_periods=40)，从episode40显示；
first40_raw_and_smoothed.csv保留分析时min_periods=1的历史平滑值。
首次PPO更新在采样8个episode之后；训练场景seed=42+episode−1。

first40_raw_and_smoothed.csv、outlier_checks.csv及analysis.json已按本实验拆分；
original_joint_analysis.md仅保留当时两类实验联合分析的原文作为历史参照。
