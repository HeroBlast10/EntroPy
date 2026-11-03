# EntroPy

带成本的股票因子研究与可审计的 ETF 模拟流程。

[英文研究说明](docs/RESEARCH_MEMO_2026-11.md) · [English](README.md) ·
[前瞻协议](docs/FORWARD_PAPER_PROTOCOL.md) · [公开分发状态](docs/PUBLIC_DISTRIBUTION_STATUS.md)

[![CI](https://github.com/HeroBlast10/EntroPy/actions/workflows/ci.yml/badge.svg)](https://github.com/HeroBlast10/EntroPy/actions/workflows/ci.yml)

## 一键示例

```bash
pip install ".[demo]"
entropy-demo
# 离线核算检查，明确使用合成数据：
entropy-demo --synthetic --output data/research/demo_smoke
```

示例下载八只当前 ETF 的免费 Yahoo 日线，沿用现有动量策略，输出价格、
模型成交、每日现金和净值及输入哈希。下载失败会停止，仅显式指定
`--synthetic` 时才使用合成数据。默认安装不包含 PyTorch。

该示例是使用事后复权数据的历史教学回放，不代表历史 PIT 股票池或真实前瞻业绩。

## 公开功能范围

- 价格与基本面数据约定、历史证券身份处理工具。
- 动量、波动率、流动性、价值质量及时序因子。
- 线性因子合成、分位数组合、约束优化。
- 有状态的执行核算、成本、风险及基准分析。
- 单因子评估与滚动样本外检查。
- ETF 模拟流程中的订单意图持久化、成交去重及账户对账。

受限研究代码、依赖它们的实验、报告、笔记本和参数配置已从公开分发中隔离。
公开导入、重建命令和安装包均不加载它们；相关实验结果也不作为可公开复现的证据展示。
本地私有备份不进入 Git 或安装包。

## 前瞻模拟协议

ETF 规则、股票池和源码哈希固定在登记中。周度决策必须使用登记后的已完成
交易日，在每周首个交易所交易日开盘前记录。缺失决策不补写，券商成交和费用
与模型成交分开。登记本身不构成业绩记录。

使用方法见[前瞻协议](docs/FORWARD_PAPER_PROTOCOL.md)。定时入口只读，不自动提交订单；
实际券商阶段仍需登录模拟 Gateway、更新行情，并通过现有资金、行情与对账门控。

## 开发与验证

```bash
pip install ".[demo,ml,ibkr,viz,dev]"
python scripts/reproduce_all.py --dry-run
python -m pytest -q --basetemp=.pytest_tmp
```

重建入口仅保留公开的因子流程。WRDS 数据需本人订阅权限，数据与券商账本不公开。
公开测试集不含受限模块的测试，数量与此前完整私有测试集不同；见
[公开分发验收](docs/PUBLIC_DISTRIBUTION_STATUS.md)。

进一步阅读：[估计噪声实验](docs/ESTIMATOR_NOISE_2026-11.md)、
[手写回测练习](docs/CORE_BACKTEST_EXERCISE.md)、
[数据词典](docs/data_dictionary.md)、[因子词典](docs/factor_dictionary_beginner.md)、
[组合词典](docs/portfolio_dictionary.md)、[交易词典](docs/trading_dictionary.md)。

简化因子风险模型不是商业 Barra 实现。当前成分试验存在历史选择与幸存者偏差；
公告时点对齐不等于财务历史版本已被证明。合成检查、历史回放和真实券商观察分别标注。

[MIT 许可](LICENSE) 仅覆盖公开分发中可按此许可提供的材料。
