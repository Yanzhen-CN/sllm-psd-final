# R30：单batch四格组合与边际效应

作业13864564，完整raw通过独立审计；计算版本51f51a29ae5bbc7bf4b216eb5a714ace96b7b9d1。24已见请求，1544主调用及52工程回归。未来384请求未使用。

正常计时包含prefill，诊断独立；三条系统控制与同DFlare四格分别解释。负数表示延迟下降。请求为探索复用，不声称新独立确认。

## 本轮结论：三机制组合没有抵回新增费用

GSM expanded：M→XP4相对XP4完整延迟+3.40%（98.75%区间+2.35%至+4.66%）。draft每轮增加1.28ms；实际推进7.756→7.756token/轮；验证轮数40.643→40.643/请求。新增推进没有覆盖新增轮成本。

MBPP full：M→XP4相对XP4完整延迟+2.52%（98.75%区间+0.83%至+4.44%）。draft每轮增加1.29ms；实际推进6.710→6.784token/轮；验证轮数46.125→45.625/请求。新增推进没有覆盖新增轮成本。

这是固定共同骨架、固定四遍的负边际证据，不证明所有初值/预算/多batch都无效。也不能把本轮24已见请求与R25的192主要来源请求及不同运行时拼成同一置信结论。系统强对照仍为同轮独立联合训练XP；新组合未胜过它。

[Comparison data](comparisons.csv)

| 来源 | 比较 | 完整延迟变化 | 98.75%区间 | 更快请求 |
| --- | --- | ---: | --- | --- |
| gsm_expanded | markov / seed | +0.13% | -4.44% 至 +4.36% | 6/14 |
| gsm_expanded | xpress / seed | -1.58% | -6.27% 至 +2.49% | 7/14 |
| gsm_expanded | markov_xpress / xpress | +3.40% | +2.35% 至 +4.66% | 0/14 |
| gsm_expanded | markov_xpress / markov | +1.69% | -0.95% 至 +4.33% | 5/14 |
| gsm_expanded | native / dflash | -12.96% | -15.69% 至 -10.09% | 14/14 |
| gsm_expanded | xpress_r4 / dflash | -38.55% | -41.29% 至 -36.09% | 14/14 |
| gsm_expanded | markov_xpress / xpress_r4 | +45.00% | +33.89% 至 +57.03% | 0/14 |
| gsm_expanded | markov_xpress / native | +1.79% | -3.15% 至 +6.05% | 5/14 |
| mbpp_full_extension | markov / seed | -1.35% | -7.67% 至 +4.89% | 5/8 |
| mbpp_full_extension | xpress / seed | -1.62% | -5.85% 至 +2.00% | 5/8 |
| mbpp_full_extension | markov_xpress / xpress | +2.52% | +0.83% 至 +4.44% | 1/8 |
| mbpp_full_extension | markov_xpress / markov | +2.68% | -4.04% 至 +8.87% | 3/8 |
| mbpp_full_extension | native / dflash | -7.77% | -17.26% 至 +2.96% | 7/8 |
| mbpp_full_extension | xpress_r4 / dflash | -19.38% | -26.14% 至 -11.75% | 8/8 |
| mbpp_full_extension | markov_xpress / xpress_r4 | +15.78% | +4.33% 至 +28.96% | 1/8 |
| mbpp_full_extension | markov_xpress / native | +0.84% | -3.66% 至 +4.80% | 2/8 |

四格交互另列[CSV](interactions.csv)。交互为负不自动证明组合优于最佳单模块；四主要比较与3%实质改善线分别核对。
正常重复顺序漂移和minimal/detailed扰动见独立审计。组件事件存在嵌套，不能与正常完整时间拼接或简单求和。
本轮固定XP四遍以隔离模块/初值作用，不是R-only预算优化；不能由该探索结果推出多请求调度收益。
[正常与阶段表](results.csv) · [组件事件](components.csv) · [比较](comparisons.csv) · [独立审计](batch0-audited-report.json)
