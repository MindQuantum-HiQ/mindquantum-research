# MOO 赛道 · 代码说明与运行指南

**方法名称**：面向多目标 Ising 优化的**迁移参数暖启动 QAOA 混合求解方法**。

本目录为**竞赛正式提交件**，核心代码即 `answer.py`（已附详细中文注释）。

---

## 1. 方法简介

赛题在同一 `a×b` 格点拓扑上给定 `k` 个相互冲突的 Ising 目标，要在有限量子采样预算下
用**超体积（HyperVolume, HV）**逼近帕累托前沿。本方法采用"经典—量子混合"框架：

- **量子侧**：以**迁移参数 QAOA**为采样引擎（免变分优化，直接用预优化参数解析缩放到
  加权含场 Ising），深度默认 `p=8`。
- **经典侧**：只做"筛选 / 评估 / 调度"，**绝不产生任何新样本**——通过组合式标量化权重集
  设计、精确非支配前沿提取、两阶段精英种子选择，把经典先验以暖启动方式回注量子线路。

两个相互独立的对外接口：

| 接口 | 任务 | 说明 |
|---|---|---|
| `main1` | 主项 | 小规模算例（`n=20, k=5`），固定 **100000 shots**，返回全部采样自旋串，评测端按样本前沿 HV 相对基线的**增益**计分 |
| `main2` | 附加项 | 大规模算例（`n=2000`），对 200000 个随机样本算能量/前沿/HV，要求与基线**逐比特一致**，仅优化**耗时** |

`main1` 三轮采样主流程（公开算例）：
`第1轮冷启动 500×100 → 稀疏覆盖选种子 → 第2轮暖启动 300×100 → 超体积贡献选种子 → 第3轮暖启动 200×100`，
合计 `100×(500+300+200)=100000`，严格等于预算；对未公开算例自动切换为"单轮 200 方向 × 500 shots"宽覆盖稳健路线。

---

## 2. 运行环境

| 组件 | 版本 |
|---|---|
| 操作系统 | Linux（Ubuntu 22.04，与判题平台同为 Linux 生态） |
| Python | 3.9（本地亦验证 3.11 可运行） |
| MindSpore Quantum | 0.12.0 |
| NumPy | 1.26.4 |
| pygmo | 2.19.5 |

> ⚠️ **跨平台一致性**：MindSpore Quantum 在不同操作系统上的采样实现存在差异，HV 数值的精确
> 复现请保持与评测端同一平台（Linux）。给定随机种子下采样结果与线程数无关。

安装示例：

```bash
pip install numpy==1.26.4 pygmo==2.19.5 mindquantum==0.12.0
```

---

## 3. 依赖文件与数据准备（重要）

`answer.py` 是"选手提交件"，本身不含 `main()`，需放回**官方评测框架**运行。运行前请保证
**同目录**存在下列由官方评测框架提供的文件（本提交目录按赛题"只交 answer.py"的规则未包含它们）：

| 文件 | 作用 | 是否必需 |
|---|---|---|
| `utils.py` | 官方公共库：问题定义 `IsingMOOProblem`、QAOA 线路构建、HV/非支配等 | **必需**（导入期即依赖） |
| `transfer_data.csv` | 官方迁移参数表（`q=2`），启动即加载 | **必需**（缺失会 `raise`） |
| `run.py` | 官方本地判题脚本（程序入口） | 运行评测所需 |
| `baseline.py` | 官方基线（评分参照） | 运行评测所需 |
| `data/public/*.npz` | 公开算例 | 运行所需 |
| `data/large/*.npz` | 大规模算例 | 跑 `main2` 所需 |
| `data/w_pool_k5_n1000_seed2026.json` | 官方权重池 | `main1` 所需 |

以上文件均可在源码仓库 `hackathon-moo-团队名称/` 目录中找到。

---

## 4. 运行方式

将 `answer.py` 与上述依赖放在同一目录后，用官方 `run.py` 调度：

```bash
python run.py --split public     # 只评测公开算例
python run.py --split all        # 公开 + 隐藏算例
# 可选：--max-cases N 只跑前 N 例
```

也可在自己的脚本里直接调用两个接口：

```python
from answer import main1, main2
r1 = main1("data/public/k5_grid4x5_00.npz")   # {'sample_used': 100000, 'sample_spins': ndarray}
r2 = main2("data/large/large_k5_grid40x50_00.npz")  # {'hv':..., 'frontier_objectives_norm':..., ...}
```

**评测硬约束**：基于 MindSpore Quantum；2 核 CPU / 4GB 内存；全部算例总运行时间 < 1 小时；
`main1` 返回的 `sample_used` 必须恰为 100000；禁止用穷举/整数规划等经典算法直接产生或修正样本。

---

## 5. 关键超参数（`answer.py` 顶部；均可用环境变量微调）

| 参数 | 取值 | 说明 |
|---|---|---|
| 轮次与采样配比 | 500/300/200 × 100 λ | 公开算例三轮"先探索后开发" |
| 暖启动混合系数 `WARM_C_FIXED` | 0.3 | 采样分布向种子邻域集中的强度 |
| 权重集池锚定占比 | 30% | 其余 70% 为结构化 + Dirichlet 补充 |
| Dirichlet 浓度 α | 0.4 | `<1` 使采样偏向单纯形边界 |
| 默认迁移深度 `P_LAYERS` | 8（公开）/ 7（非公开） | 免变分深层 QAOA |
| γ 全局缩放 `GAMMA_SCALE` | 0.85（p=8）/ 0.75（深层与非公开） | 参数迁移解析缩放系数 |
| 种子 λ 容量上限 | 2 | 防止预算向少数方向坍缩 |
| `main2` 并行进程数 | 2 | 匹配评测核数 |
| `main2` 块大小 | 8192 | 摊薄每块固定开销 |

环境变量示例：`MOO_MAIN1_BUDGET_S`（main1 墙钟预算，默认 3200s）、`MOO_WEIGHT_POOL_PATH`（权重池路径）。

---

## 6. 核心函数职责

| `answer.py` 中的函数 | 职责 |
|---|---|
| `_initial_lambda_set` / `_structured_simplex` / `_maximin_lambda_ids*` | 组合式标量化权重集构造 |
| `_mixed_depth_route` | 逐例混合深度路由 |
| `exact_frontier_from_lambda_unique_batches`（utils） | 精确前沿提取（两级非支配筛选） |
| `_select_sparse_seeds` / `_select_hv_seeds` / `_select_next_seed_bank` | 两阶段精英种子选择 |
| `main1` | 三轮采样主流程与预算控制 |
| `_split_worker` / `_main2_split` | 随机流跳跃并行（结果逐比特一致） |
| `_nd_idx_incremental` | 增量非支配筛选 |
| `_large_random_frontier_hv_fast` | 单进程优化回退路径 |
| `main2` | 并行调度与回退 |

---

## 7. 说明

本目录 `answer.py` 为**正式提交版**，本次整理**仅补充了中文注释与 docstring，未改动任何算法
逻辑**。可用 AST 比对校验：去除全部 docstring 后，其语法树与原始提交版逐行一致（即所有可执行
语句、数值常量、字符串字面量完全相同）。
