# chance：量子启发算法赛道

本目录收录团队“chance”在 2026 MindSpore Quantum 量子启发算法赛道中的加权 Max-Cut 求解代码与论文。方法结合有符号最大权生成森林热启动、贪心单自旋局部搜索与 MindQuantum QAIA 的弹道模拟分岔（bSB）搜索。

## 文件

| 文件 | 说明 |
| --- | --- |
| `main.py` | 参赛代码；官方评测入口为 `maxcut_solver` |
| `paper.pdf` | 方法、实验结果与实现边界 |
| `requirements.txt` | 复验使用的主要 Python 依赖版本 |

官方训练数据与评测脚本未随本目录再分发。

## 运行环境

论文与提交材料记录的本地验证环境为：

- Python 3.11.15
- MindQuantum 0.12.0
- NumPy 2.4.6
- SciPy 1.17.1
- PyTorch 2.12.0（CPU）

建议在 Python 3.11 环境中安装依赖：

```bash
python -m pip install -r requirements.txt
```

然后确认 MindQuantum 官方 QAIA bSB 接口可用：

```bash
python -c "from mindquantum.algorithm.qaia import BSB; print('BSB import OK')"
```

`main.py` 调用的是 `mindquantum.algorithm.qaia.BSB`，不依赖仓库中的本地 `qaia/` 示例目录。

## 评测入口

判题所需的核心入口为：

```python
maxcut_solver(G_csr, cut_value_baseline=None)
```

返回值是长度为节点数的 `numpy.ndarray`，数据类型为 `int8`，且每个元素严格为 `-1` 或 `+1`。

## 数据与运行方式

本地复现时，请将主办方提供的 `Graph_data/` 目录放在 `main.py` 同级目录：

```text
.
├── main.py
└── Graph_data/
    ├── block5.txt
    └── ...
```

然后执行：

```bash
python main.py
```

若使用主办方提供的 `judger.py`，将其与 `main.py` 及 `Graph_data/` 放在同一目录，再执行：

```bash
python judger.py
```

官方判题程序可直接从 `main.py` 导入 `read_graph_file` 和 `maxcut_solver`。

## 默认配置

论文和提交结果对应默认配置，运行时不应设置消融实验环境变量。主要默认值为：

- `FOREST_EDGE_FRAC=0.75`：尝试只向 MST 提交键值最大的约 75% 候选边；如果该筛选拆分原连通分量，自动回退到全部边。
- `SB_NITER=25`：bSB 热启动逃逸的迭代数。
- `SB_GAMMA=0`：不使用额外外场。
- `STALL_LIMIT=3`：连续三个实际候选未改进时停止。
- `BASELINE_ORACLE=0`：默认不读取基准割值来控制触发或停止。

`BASELINE_ORACLE=1` 只保留用于论文中的非默认消融对比，不属于本次提交配置。

## 异常说明

如果 MindQuantum 不可用，程序会跳过 bSB 候选并继续经典森林与局部搜索；但要复现论文中含 QAIA 的完整流程，必须先通过上述 BSB 导入检查。

## 来源与许可

代码基于赛事官方模板接口开发，不包含官方数据集或评测脚本。本目录随父仓库按 Apache-2.0 许可证发布；第三方依赖遵循各自许可证。
