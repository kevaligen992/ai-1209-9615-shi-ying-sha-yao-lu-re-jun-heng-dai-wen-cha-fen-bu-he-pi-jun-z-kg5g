> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Silica Kiln Pad (`silica_kiln_pad`)

高纯石英砂连续推板窑炉多温区热均衡带温差分布批处理评估系统，纯 Python 3.11 标准库实现。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m silica_kiln_pad.cli demo
PYTHONPATH=src python3 -m silica_kiln_pad.cli bench --items 400
PYTHONPATH=src python3 -m silica_kiln_pad.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m silica_kiln_pad.cli serve --host 0.0.0.0 --port 8000
```

## 核心能力

- **空推板与陶瓷填充槽位零贡献隔离**：在合批与统计之前将空推板（`EMPTY_PUSHER`）、陶瓷间隔板（`SPACER_CERAMIC`）及传感器故障哨兵位严格置零，防止填充槽拉偏温区均值、方差或上下界。
- **未来推板周期围栏**：按截止推板周期号与推进时间戳严格隔离未来周期遥测，避免跨期数据泄漏至当前批次基准。
- **多形态批处理确定性对齐**：支持逐条、非均匀微批、全批、乱序重排与多采集分片并行归约的数值等价，并在大偏移基准温度与极尺度热通量下保持稳健。
- **SQLite WAL 规则账本与版本回滚**：基于 `BEGIN IMMEDIATE` 乐观锁与幂等键去重持久化热均衡参数版本、分片对账与迟到分片撤回；规则回滚后自动轮换 `epoch_token`，阻断下游陈旧累积态与漂移基线污染。

## 目录结构

- `src/silica_kiln_pad/hearth_zone_feed/`：多温区推板遥测接入、微批切分、填充标识与未来周期围栏
- `src/silica_kiln_pad/spacer_bay_isolator/`：温区温差缩放、填充/故障槽位零贡献隔离与零方差保护
- `src/silica_kiln_pad/quartz_flux_reduce/`：跨温区/跨分片确定性热通量归约与顺序不变性合并
- `src/silica_kiln_pad/thermal_grad_accum/`：窑炉热损梯度微批累积、范数裁剪、衰减调度与版本绑定
- `src/silica_kiln_pad/crown_bias_fence/`：窑顶热电偶漂移门限裁决、离群槽降权与陈旧版本隔离
- `src/silica_kiln_pad/kiln_ledger_wal/`：SQLite WAL 规则版本账本、乐观锁提交、幂等重放与迟到分片撤回
- `src/silica_kiln_pad/flux_pad_replay/`：多态批处理对拍校验器与内存/时延线性缩放基准探针
- `src/silica_kiln_pad/coordinator.py`：端到端评估编排器
- `src/silica_kiln_pad/http_api.py`：标准库 `ThreadingHTTPServer` 诊断与评估接口
- `src/silica_kiln_pad/cli.py`：命令行入口（`demo` / `bench` / `fault-replay` / `serve`）

## 快速运行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m silica_kiln_pad.cli demo
PYTHONPATH=src python3 -m silica_kiln_pad.cli bench --items 2000 --micro-batch 32
PYTHONPATH=src python3 -m silica_kiln_pad.cli fault-replay
PYTHONPATH=src python3 -m silica_kiln_pad.cli serve --host 0.0.0.0 --port 8000
```

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18374` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18374/healthz
docker compose down --remove-orphans -v
```
