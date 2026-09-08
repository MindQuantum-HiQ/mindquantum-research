# 代码就看一行：量子启发算法赛道作品

本目录收录团队“代码就看一行”在 2026 量子启发算法赛道中的参赛代码。求解器面向加权 Max-Cut，组合使用 MindQuantum QAIA、谱初始化、生成树初始化、贪心单点翻转和稳定性扰动。

## 文件

- `main.py`：参赛求解器及官方本地评测入口。
- `requirements.txt`：本项目复验环境的主要依赖版本。

官方 `Graph_data/`、判题脚本、日志、缓存、参数搜索结果和历史备份未随本目录分发。

## 环境与运行

复验环境为 Python 3.10。安装依赖后，将本目录放入官方模板，使 `Graph_data/` 与 `main.py` 同级：

```powershell
python -m pip install -r requirements.txt
python main.py
```

## 来源与许可

QAIA 实现直接复用 `mindquantum.algorithm.qaia` 公共 API，其余代码基于赛事官方模板接口开发。第三方依赖遵循各自许可证；本目录随父仓库按 Apache-2.0 许可证发布。
