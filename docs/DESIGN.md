# 系统架构设计 (`docs/DESIGN.md`)

## 1. 模块分层与单向依赖拓扑

系统按职责拆分为七个物理独立的领域子包与顶层编排入口，依赖关系构成严格无环有向图，跨子包调用仅经由各自公开门面（`__init__.py`、`contracts.py`、`service.py`）：

```
hearth_zone_feed          kiln_ledger_wal
       |                         |
       v                         v
spacer_bay_isolator <------------+
       |                         |
       v                         |
quartz_flux_reduce <-------------+
       |                         |
       v                         |
thermal_grad_accum <-------------+
       |                         |
       v                         |
crown_bias_fence <---------------+
       |
       v
flux_pad_replay (对拍验证与线性复杂度基准)
```

- **遥测接入层 (`hearth_zone_feed`)**：将原始推板采样按推进周期、温区与微批大小切片，标记空推板/陶瓷间隔板角色，执行未来推板周期围栏，产出不可变 `CycleSlice`。
- **填充隔离层 (`spacer_bay_isolator`)**：结合当前生效 `KilnRuleSnapshot` 的温区目标温度与缩放系数，隔离填充槽与故障哨兵；采用双阶段锚点平移与高精度累加，防止大偏移抵消与零方差除零。
- **跨温区归约层 (`quartz_flux_reduce`)**：按复合主键 `(zone_id, cycle_id, tray_seq, sample_id)` 规范化排序，利用高精度十进制累积与平行二阶矩合成公式合并多分片局部状态，确保任意切批与乱序下的结果不变性。
- **梯度累积调度层 (`thermal_grad_accum`)**：按有效活跃权重总和归一化跨微批热损梯度，执行范数裁剪与步进衰减，并将 `AccumulatorState` 强绑定到 `(rule_version, epoch_token)`。
- **窑顶偏置裁决层 (`crown_bias_fence`)**：监测窑顶热电偶漂移并对离群槽位施加平滑降权，写入前二次校验 `kiln_ledger_wal` 活跃版本与 `epoch_token`，并拒绝越界未来周期更新。
- **WAL 规则账本层 (`kiln_ledger_wal`)**：基于 SQLite WAL 持久化规则版本表、批次提交主表、分片明细表与陈旧检查点隔离表；通过 `BEGIN IMMEDIATE` 实现乐观锁、幂等重放、迟到分片撤回与版本回滚。
- **对拍与压测层 (`flux_pad_replay`)**：在内存中组织逐条、不均匀微批、全批、乱序排列与多节点分片对拍，并利用 `tracemalloc` 验证线性扩展内存与时延边界。

## 2. 跨模块版本回滚与状态隔离机制

当现场工艺需要从 `v2.0` 回滚到 `v1.0` 时：
1. `kiln_ledger_wal.rollback_rule_version` 在 `BEGIN IMMEDIATE` 事务内切换 `is_active` 标志，递增全局 `lock_rev`，生成新的 `epoch_token`，并将旧版本关联的在途检查点标记为已隔离。
2. `thermal_grad_accum` 检出 `(rule_version, epoch_token)` 与新快照不一致时拒绝继续累加，强制重置或丢弃陈旧累积梯度。
3. `crown_bias_fence` 拒绝基于旧版本产生的漂移基线提交至新周期账本，保证回滚后的温差评估完全基于目标规则重算。

## 3. HTTP 与 CLI 运行入口

- `coordinator.py` 串联接入、隔离、归约、累积、裁决与账本提交，对外暴露结构化评估、回滚与撤回方法。
- `http_api.py` 基于标准库 `ThreadingHTTPServer` 提供健康检查、路由清单、规则查询、批次评估、版本回滚与分片撤回接口。
- `cli.py` 提供 `demo`、`bench`、`fault-replay` 与 `serve` 四个子命令，所有计算与测试均零外部依赖运行。
