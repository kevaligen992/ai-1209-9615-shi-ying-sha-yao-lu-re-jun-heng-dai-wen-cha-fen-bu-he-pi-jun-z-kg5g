# 契约规范 (`docs/SPEC.md`)

## 1. 推板槽位角色与缺失判定

每条窑炉遥测记录 `ZoneTraySample` 包含以下关键字段：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `sample_id` | `str` | 槽位唯一标识 |
| `zone_id` | `str` | 温区名称（如 `PREHEAT_A` / `SOAK_B` / `EQUIL_C` / `COOL_D`） |
| `shard_id` | `str` | 采集边缘分片编号 |
| `cycle_id` | `int` | 推板推进周期序号（单调递增） |
| `push_ts_sec` | `float` | 推板推进时间戳（秒） |
| `tray_seq` | `int` | 推板行内槽位序号 |
| `temp_c` | `float \| None` | 实测温度（摄氏度） |
| `flux_mw` | `float` | 槽位热通量读数（毫瓦级或高偏移计数） |
| `tray_weight` | `float` | 装砂有效载荷权重 |
| `role` | `SlotRole` | `ACTIVE_QUARTZ` / `EMPTY_PUSHER` / `SPACER_CERAMIC` / `SENSOR_FAULT` |

无效槽位规则：
1. `role != ACTIVE_QUARTZ` 一律视为非活跃填充或故障槽位；
2. `temp_c is None`、非有限浮点（`NaN`/`Inf`）、或 `temp_c <= -900.0` 视为传感器故障哨兵；
3. 非活跃或负权重槽位在隔离阶段被赋予 `effective_weight = 0.0` 与 `scaled_delta = 0.0`，不计入 `active_count`、温差均值、二阶中心矩及极值边界。

## 2. 未来周期围栏

切批函数接收 `cutoff_cycle` 与可选 `cutoff_ts_sec`：
- 若 `sample.cycle_id > cutoff_cycle` 或（给定 `cutoff_ts_sec` 时）`sample.push_ts_sec > cutoff_ts_sec`，该槽位被隔离计入 `fenced_future_count`，严禁进入当期活跃批、缩放锚点或漂移基线。

## 3. 数值对齐与精度契约

- **逐条 / 微批 / 合批 / 乱序 / 多分片等价性**：对同一批非未来活跃槽位集合，在任意切批尺寸、槽位顺序排列与分片组合方式下，归约得到的活跃计数、加权温差均值、二阶中心矩与热通量总和误差须控制在 `1e-12` 以内。
- **零方差与空有效批保护**：当活跃槽位温度完全一致（方差为 `0.0`）或当前批次全部为填充槽位时，标准化输出与梯度计算须返回确定性零值，不得抛出除零异常或产生 `NaN`/`Inf`。
- **大偏移与极尺度稳健性**：对于 `1e8` 以上高基准偏移与跨越数十数量级的对数域权重指数，缩放前均先减去规范参考锚点或最大得分偏移量。

## 4. 规则版本、乐观锁与幂等提交

`kiln_ledger_wal` 使用 SQLite WAL 模式及 `BEGIN IMMEDIATE` 事务：
- 每次提交携带 `batch_id`、`idempotency_key` 与 `expected_lock_rev`。
- 相同 `idempotency_key` 且载荷摘要一致时返回已提交回执；载荷摘要不同则拒绝并发覆盖。
- 乐观锁版本不匹配时拒绝写入并抛出冲突异常。
- 规则版本切换或回滚会递增 `lock_rev` 并轮换 `epoch_token`；任何携带旧 `epoch_token` 或旧 `rule_version` 的梯度累积器及热电偶基线均被拒绝与隔离。
- 迟到或异常分片撤回后，账本重算非撤回分片的净活跃总计并更新水位。
