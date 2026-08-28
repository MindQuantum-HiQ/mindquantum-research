# QAIA 赛道 · 代码说明与运行指南

**方法名称**：基于**模拟分岔（Simulated Bifurcation, SB）量子启发算法**的大规模 Max-Cut 求解。

本目录为**竞赛正式提交件**，核心代码即 `main.py`（已附详细中文注释）。

---

## 1. 方法简介

赛题把基因组单倍型定相建模为大规模加权 **Max-Cut**（节点 4千~1.5万、边 44万~340万）。
本方法以 MindSpore Quantum 的 **SB（DSB/BSB，模拟分岔）** 为核心优化器，经典部分仅作辅助。
关键洞察：评分把精度取 **1000 次幂**，故目标是"每张图精确触达基准割值 + 总耗时尽量短"。

**五阶段求解流水线**（`maxcut_solver` 编排）：

1. **多档生成森林暖启动 + SB 主搜索**：不同权重裁剪档得到不同树形/盆地，SB 从每个森林
   初值爬升到最优割，本图达基准即早停；
2. **自适应升档安全网**：难图用更多 clip 盆地 + 更大 `n_iter`（500/2000）重试；
3. **受挫子图分解 + 子图 SB 精修**：把未满足边诱导的连通子块取出，固定边界折算为外场 `h`，
   在子块上用 SB 重求解；
4. **单点翻转抛光**：最终兜底局部优化（通常 0 次翻转，即 SB 输出已是局部最优）。

求解器**强制加载** MindSpore Quantum 的 QAIA 模块，若一次 SB 调用都未成功即抛异常、
**拒绝返回纯经典结果**；每图输出一行 `[QAIA-audit]` 日志记录 SB 的逐图执行与贡献。

实测结果：12 张图全部达基准，总耗时约 12s（基准 205s），最终得分约 **97.60/100**。

---

## 2. 运行环境

| 组件 | 版本 |
|---|---|
| Python | 3.11 |
| MindSpore Quantum | 0.12.0 |
| NumPy | 1.26.4 |
| SciPy | 1.17.1 |
| PyTorch | 2.12.0 |

> 求解全程仅用 CPU。SB 演化与初值扰动均使用固定随机种子（`np.random.seed(666)` 及各阶段
> `default_rng`），同一环境下逐图割值可复现，仅耗时随运行小幅波动。

安装示例：

```bash
pip install numpy==1.26.4 scipy==1.17.1 torch==2.12.0 mindquantum==0.12.0
```

---

## 3. 依赖文件与数据准备（重要）

`main.py` 是"选手提交件"（按赛题"只交 main.py"的规则，本提交目录未包含数据与评测脚本）。
运行前需准备：

| 项 | 作用 | 是否必需 |
|---|---|---|
| `Graph_data/*.txt` | 图数据实例（放在**与 `main.py` 同目录**的 `Graph_data/` 下） | **必需** |
| `judger.py` | 官方线上同款判题程序（`import` 本文件的 `read_graph_file` / `maxcut_solver`） | 跑判题所需 |
| MindSpore Quantum | 提供 SB（DSB/BSB）核心求解器 | **必需** |

图数据格式（`.txt`）：

- 第 1 行元数据：`节点数 边数 基准割值 基准耗时(秒)`；
- 其后每行一条边：`node_i node_j 权重`（权重可为负，节点编号从 1 开始）。

> `main.py` 优先加载框架 `mindquantum.algorithm.qaia`；若本地无框架，会回退到同名本地
> `qaia/` 包（本提交未附带，需要时可从源码仓库 `hackathon-qaia-团队名称/qaia/` 取得）。

上述数据与脚本均可在源码仓库 `hackathon-qaia-团队名称/` 目录中找到。

---

## 4. 运行方式

将 `main.py` 与图数据目录 `Graph_data/` 放在一起后：

```bash
python main.py            # 本地自评：逐图打印割值/耗时，末尾汇总最终得分
python judger.py          # 线上同款判题程序
```

**评测硬约束**：必须基于 MindSpore Quantum；2 核 CPU / 4GB 内存；全部图总运行时间 < 1 小时。
`read_graph_file` 等标注"禁止改动"的函数为官方提供，不得修改。

---

## 5. 关键超参数（`main.py` 顶部；均可由同名环境变量覆盖）

| 参数 | 默认值 | 含义 |
|---|---|---|
| `QAIA_N_ITER` | 30 | SB 主搜索单次演化的迭代步数（速度参数，非精度参数） |
| `QAIA_BATCH` | 16 | SB 批采样规模 |
| `QAIA_MAX_RESTARTS` | 6 | 每个盆地内最大重启次数 |
| `QAIA_PATIENCE` | 1 | 连续无提升的重启上限（早停） |
| `QAIA_WARM_CLIPS` | 20,40,50,60,70,80,90 | 生成森林的权重裁剪分位档（外加原始 \|w\|） |
| `QAIA_ESCALATE_ITERS` | 500,2000 | 升档安全网使用的更大 `n_iter` |
| `QAIA_PER_GRAPH_SECONDS` | 45 | 单图 SB 搜索时间预算 |
| `QAIA_SUBGRAPH_SECONDS` | 10 | 子图精修时间预算 |
| `QAIA_TOTAL_BUDGET_SECONDS` | 2400 | 全局总时间预算 |

例：`QAIA_VERBOSE=0 python main.py` 可关闭逐次 SB 的详细日志。

---

## 6. 核心函数职责

| `main.py` 中的函数 | 职责 |
|---|---|
| `read_graph_file` / `calculate_cut_value` 等 | 官方提供、"禁止改动"的读图与割值工具 |
| `_signed_spanning_forest` | 带符号生成森林暖启动 |
| `_qaia_main_search` | SB 主搜索（DSB/BSB、多重启、达标即停） |
| `_frustrated_components` / `_subgraph_qaia_refine` | 受挫子图分解 + 子图 SB 精修 |
| `_one_flip_polish` | 单点翻转抛光 |
| `maxcut_solver` | 五阶段主流程与时间预算管理 |
| `__main__` | 本地评分流程（加权精度分 × 时间效率分 × 100） |

---

## 7. 运行日志（QAIA-audit）

每张图会输出一行 `[QAIA-audit]`，可核查 SB 的实际执行：

```
[QAIA-audit] N=4434 SB_calls=1 | classical_forest=101324.36813(99.9743%) -> raw_SB=101350.40449(100.0000%) raw_gain=+26.03636 | ... [QAIA决定性]
```

字段含义：SB 实际调用次数、经典森林初值割值、raw SB 割值（抛光前）、SB 相对经典初值的
提升量、最终抛光增量，以及角色判定（"QAIA 决定性"或"QAIA 确认(经典初值已最优)"）。

---

## 8. 说明

本目录 `main.py` 为**正式提交版**，本次整理**仅补充/完善了中文注释与 docstring，未改动任何
算法逻辑**。可用 AST 比对校验：去除全部 docstring 后，其语法树与原始提交版逐行一致（即所有
可执行语句、数值常量、字符串字面量完全相同）。
