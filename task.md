# Event-RGBD Collector 高负载 Align 与恢复任务

## 当前目标

解决两类时间同步问题：

1. 单侧缺帧后产生整帧级 residual，并被 `deltaOrbToEvs_` 错误吸收。
2. 高事件负载下 event 处理持续落后，Sync 不断丢弃历史 event/RGB，最终长期不再生成 pair。

允许出现明确记录的数据缺口，但必须满足：

- 不输出错误 RGB/event pair。
- 不把离散 frame phase 当作时钟漂移。
- event 过载后能够放弃旧数据、追赶实时位置并恢复同步。
- 丢失发生在哪一层、影响哪个 trigger 区间必须可追踪。

当前阶段不处理：

- Orbbec 画质、曝光、增益、白平衡、清晰度和焦距。
- 空间标定、外参和重投影误差。
- 直接引入 GPU；先解决回调阻塞、复制、队列和写盘结构问题。

## 概念约定

### CD batch

一次 `cam_.cd().add_callback(begin, end)` 收到的 `[begin, end)` 事件包。batch 边界由 SDK、USB 和解码缓存决定，不代表一个硬件拍摄周期。

### Trigger slice

两个连续合法 rising trigger 之间的物理事件区间：

```text
slice i = [trigger i, trigger i+1]
```

一个 batch 可能横跨两个或更多 slice；一个 slice 也可能由多个 batch 组成。

### Complete slice

对应 trigger 区间内没有已知 CD batch/event 丢失的 slice。只要区间内发生主动丢弃、队列溢出或来源不确定，就必须标记为 incomplete，不能伪装成完整数据。

### Source lag

event 解码时间相对 host 实时时间增长的落后量。由于设备时钟与 host 时钟不同，使用相对变化计算：

```text
lag_growth =
    (current_host_receipt - first_host_receipt)
  - (current_event_ts - first_event_ts)
```

## 已确认的问题

### data811：离散缺帧与错误 EMA

- 正常 `event_minus_rgb_mapped_us` 通常只有十几微秒。
- 单侧缺帧后会出现约 `±33333/±66666/±99999 us` residual。
- 原 nearest-timestamp 逻辑会无条件输出错误 pair。
- 原逻辑会以 `DRIFT_ALPHA=0.1` 将错误 residual 写入 `deltaOrbToEvs_`。

### data813：高负载下失去同步活性

- [x] 程序和两个相机线程实际运行约 15 分钟。
- [x] 只有前约 `280.3 s` 形成可保存 pair。
- [x] 最终 Sync 产生 7336 pair，Recorder 写入 4275，Recorder 丢弃 3061。
- [x] 后期 `EvsBuf=0`、`PairQueue=0`，没有新 pair。
- [x] `Phase EvsDrop` 持续增加，说明到达 Sync 的 event slice 已经明显落后。
- [x] `OrbDrop` 持续增加，说明 RGB 因没有同时间段 event 被 stall guard 丢弃。
- [x] 15 分钟末 `Trig accepted` 仅以约 `1.8/s` 推进，远低于预期约 `30/s`，表明 event 解码/回调链路严重积压。
- [x] 已保存 pair residual 为 `-36～+3 us`，未保存明显错误 pair。
- [x] 当前状态实现了“拒绝错误 pair”，但没有实现“长期 backlog 后恢复”。

注意：当前 `eventRate_`/`evsFps_` 统计会因 `newSliceReady_` 未正确消费而重复累计同一 slice，不能作为真实输入速率。

## 修复原则

- trigger、frame index、sequence 和 timestamp 周期推进量共同验证连续性。
- 超过门限的候选不得生成 `SyncedPair`。
- 长期吞吐不足不能依靠扩大 buffer 解决；buffer 只吸收短暂抖动。
- 主动丢 event 必须尽可能早，不能等历史数据到达 Sync 后再逐个丢弃。
- 默认使用完整性模式：受损 slice 整体丢弃，不默认对保留 slice 做事件降采样。
- trigger 必须保留；即使 CD event 全空或丢失，也要保留 trigger 区间/gap descriptor。
- 不确定期间停止输出 pair，恢复时宁可多丢数据，也不能猜测相位。

## 1. 运行期匹配门限（已完成）

修改位置：`SyncProcessor::syncLoop()`。

- [x] 移除无条件 nearest-timestamp 配对。
- [x] 使用两个队列的最旧候选进行匹配。
- [x] 设置 `MATCH_TOLERANCE_US = 33333 / 2`。
- [x] residual 超过门限时不生成 pair。
- [x] 根据 residual 和连续性证据丢弃确定过旧的一侧。
- [x] 比较 Orbbec raw index、produced seq、timestamp 推进量。
- [x] 比较 event slice seq、trigger seq、timestamp 推进量。
- [x] 双方共同跨越相同周期时允许继续配对。
- [x] 增加 phase reject/drop 计数和限频日志。

## 2. 时钟漂移保护（已完成）

- [x] 只有通过匹配门限的 pair 才可能更新 EMA。
- [x] 只有双方单周期连续时才允许更新 EMA。
- [x] 漂移样本 residual 限制为 `2000 us`。
- [x] 单次 `deltaOrbToEvs_` 更新限制为 `100 us`。
- [x] 拒绝错配后冻结 EMA，等待连续 5 个正确 pair。
- [x] 记录 rejected drift sample 和 recovery pair 数。

## 3. Event 生产端实时性与监控

修改位置：`PropheseeProcessor`。

- [x] 修正 `newSliceReady_` 导致 `eventRate_`/`evsFps_` 重复计数的问题。
- [x] 使用 CD callback 的真实 batch 数量、事件数和 timestamp 范围计算 event rate。
- [x] 记录 CD batch：事件数、首尾 timestamp、callback host receipt 和 callback 耗时。
- [x] 记录 trigger：timestamp、host receipt、间隔、估计跨越周期数。
- [x] 计算并周期输出 `sourceLagGrowthUs`。
- [x] 记录 `eventBuffer_` 事件数、容量、覆盖时长和峰值。
- [x] 分别统计 SDK/回调落后、CD batch 主动丢弃、slice queue 丢弃。
- [x] 为异常状态增加限频日志，不能只在成功 pair 的 CSV 中记录。

阶段 A 的监控按 5 秒窗口输出 `Event Source Monitor`。CD callback 时延使用窗口
average/p95/p99/max，内存字节数当前只统计 `CdEvent` payload，不包含 STL 容器本身的
少量管理开销。`sourceLagGrowthUs` 是 SDK/decoder/callback 整条来源链路的落后代理量，
不是 SDK 明确报告的硬件丢包数。阶段 A 尚未主动丢 CD batch，因此该计数应保持为 0；
现有 slice queue 满时的旧 slice 丢弃已单独计数。

初始 overload 判定建议：

- source lag `< 1 frame`：正常。
- source lag `> 2 frames`：警告。
- source lag `> 5 frames` 或有界队列满：进入 shedding/catch-up。

阈值最终由压力测试调整，不能直接视为固定设备参数。

## 4. 关闭非必要 Event Preview

当前 `PeriodicFrameGenerationAlgorithm` 只用于 dashboard event 图像，但即使 `--no-display` 仍在 CD callback 中处理全部事件。

- [ ] 将是否生成 event preview 传入 `PropheseeProcessor`。
- [ ] `--no-display` 时不创建 `PeriodicFrameGenerationAlgorithm`。
- [ ] `--no-display` 时 CD callback 不调用 `frameGen.process_events()`。
- [ ] 若需要显示，preview 只消费最新数据，允许独立丢帧。
- [ ] 评估使用支持多线程处理的 `CDFrameGenerator`，但不能让显示阻塞采集。
- [ ] 对比 preview 开/关时的 callback p95/p99、trigger rate 和 source lag。

## 5. CD Batch 有界队列与独立切片线程

目标数据流：

```text
Metavision callback
    -> bounded CD batch queue
    -> EventSlicer thread
    -> bounded trigger-slice queue
    -> SyncProcessor
```

- [ ] CD callback 只完成轻量复制/移动、统计和入队，立即返回。
- [ ] 不保存 SDK callback 的裸 `begin/end` 指针；事件内存必须由应用或 SDK shared buffer 持有。
- [ ] 使用预分配 chunk/vector pool，避免每个 batch 动态分配。
- [ ] Trigger marker 使用独立高优先级队列或与 CD batch 统一按 timestamp 排序。
- [ ] 在独立 slicer 线程中根据 trigger timestamp 形成 slice。
- [ ] 替换每个 trigger 都构造 `sliceEvents + remaining` 的双 vector 全量复制。
- [ ] 评估 chunk/deque + 时间戳游标，消费完成后直接释放整块。
- [ ] 确认 CD callback 与 trigger callback 的线程模型；若可能并发，保护共享状态。
- [ ] 评估 Metavision `CameraStreamSlicer`；它可提供有限队列和时间/event-count 切片，但不是 trigger-to-trigger 的直接替代品。

Buffer 原则：

- 按覆盖时间或总字节数限制，而不是只按元素个数。
- CD queue 初始只允许约 `100～200 ms` 数据。
- slice queue 初始约 `5～10` 个周期，不保留数秒历史数据。
- 队列满时必须 non-blocking，优先丢弃旧 CD batch 以追赶最新数据。

## 6. 完整 Slice 与主动 Event Shedding

默认使用完整性模式，不默认保存部分 event：

- [ ] 扩展 `EventSliceData`：

```cpp
bool complete;
uint64_t inputEventCount;
uint64_t savedEventCount;
uint64_t droppedEventCount;
DropReason dropReason;
```

- [ ] 每两个合法 trigger 始终生成一个 slice descriptor，允许 `events` 为空。
- [ ] 只要区间内有 CD batch 丢失，标记 `complete=false`。
- [ ] incomplete slice 默认不生成可保存 pair，并丢弃对应 RGB。
- [ ] 记录 gap 的起止 trigger、timestamp、丢失事件数和原因。
- [ ] 队列满时快速丢弃 batch，不能等待消费者腾出空间。
- [ ] overload 解除后，下一完整 trigger 区间可以重新参与同步。

完整性模式与当前逻辑不同：当前逻辑假设收到的事件完整、静默丢 slice、跳过空 slice，并可能长期处理历史数据。

## 7. Sync `CATCH_UP` 状态

逐个丢 event/RGB 只能处理短暂缺帧，不能处理持续 backlog。

- [ ] 增加状态：`ALIGNED`、`CATCH_UP`、`RECOVERING`。
- [ ] source lag 或连续 phase reject 超过阈值时进入 `CATCH_UP`。
- [ ] `CATCH_UP` 期间停止生成 pair并冻结 `deltaOrbToEvs_`。
- [ ] 批量清理已经确定过期的 `orbBuf_`、`evsBuf_` 和 CD batch。
- [ ] 若 event decoder 自身仍在处理历史 raw data，等待/触发生产端 shedding，不能只清 Sync buffer。
- [ ] event timestamp 重新接近实时后选择最新候选。
- [ ] 连续 3～5 个 residual/连续性均正确的候选后进入 `ALIGNED`。
- [ ] 恢复后开启新的 sync epoch，并明确记录中间 gap。
- [ ] 若 timestamp 重置或相位不唯一，执行重新 bootstrap，不猜测匹配关系。

正确性目标：可以保证不在不确定期间输出 pair，但不能保证不丢数据，也不能在 trigger/timestamp 证据不足时保证唯一恢复相位。

## 8. Recorder 与 HDF5 背压

data813 已证明 Recorder 在 event backlog 前已经无法维持输入速率。

- [ ] `DataRecorder::enqueue()` 先检查容量，再复制完整 event/RGBD payload。
- [ ] enqueue 返回明确结果和 drop reason。
- [ ] Recorder 过载时继续按完整 pair 丢弃。
- [ ] 队列按总字节数限制并记录驻留内存，不只按 task 数量。
- [ ] 减少 `pairFront_`、`pairQueue_`、main、Recorder 之间的 event vector 全量复制。
- [ ] 使用 move 或 `shared_ptr<const EventBuffer>` 传递只读 payload。
- [ ] 当前 4 个 HDF5 worker 被 `g_hdf5Mutex` 包围，实际 HDF5 create/write/close 串行；先改为一个明确的顺序 writer 并减少无效并发。
- [ ] 评估连续/分片 HDF5：事件连续 dataset + 每个 slice 的 offset/count/start/end 索引。
- [ ] 如考虑移除 HDF5 mutex，先用 `H5is_library_threadsafe()` 验证库，并进行真实 benchmark。
- [ ] 将每帧单文件与连续文件在吞吐、恢复能力和分析便利性上对比。

## 9. 有损降采样、ERC 与 GPU

### Event 降采样

- [ ] 默认关闭。
- [ ] 仅在下游明确允许有损 event 时启用。
- [ ] 保存 sampling method、参数、输入/输出事件数和 `complete=false`。
- [ ] 分别验证均匀 stride、时间栅格、空间栅格和 per-pixel refractory 对 blinking/标定的偏差。
- [ ] 不使用简单的“达到上限后截断”，避免系统性丢失 slice 后半段。

降采样会改变事件密度、极性比例和高频 burst，不能用于需要原始 event rate/时间响应真实性的实验。

### ERC

- [ ] 当前配置为 `20 M CD events/s`。
- [ ] 在 20M、10M、5M 下分别进行压力测试。
- [ ] 明确 ERC 控制 CD event 输出目标，不改变 RGB fps 或 trigger fps。
- [ ] 记录 ERC 配置，因为它属于传感器端有损限流。

### GPU

- [x] 当前 CMake 和源码未启用 CUDA/OpenCL/OpenCV CUDA，当前路径全部使用 CPU。
- [ ] 暂不把 GPU 作为首要修复手段。
- [ ] CPU 数据流稳定后，再评估 GPU event preview、图像编码或离线算法。

GPU 不能直接解决 SDK callback 阻塞、trigger 解码落后、HDF5 文件创建和错误 buffer 设计。

## 10. 已完成的离线回归

- [x] Release 编译通过。
- [x] 合成正常序列：不丢数据，最大 residual `6 us`。
- [x] Orbbec 缺 1 帧：只丢 1 个旧 event。
- [x] Event 缺 1 帧：只丢 1 个旧 Orbbec。
- [x] 单侧缺 3 帧：只丢对应 3 个另一侧候选。
- [x] 双方共同缺 3 帧：不产生额外单侧丢弃。
- [x] data811 九组 CSV 解耦重放：输出 pair 最大 residual `262 us`。

data811 回归锚点：

- [x] `songling_arm_motion idx=1203`
- [x] `songling_camera_motion idx=1429`
- [x] `songling_mixed_motion idx=481`
- [x] `songling_straight_arm_camera_motion_both idx=1696`
- [x] `songling_straight_arm_camera_motion_rgbd_only idx=1537`
- [x] `xinghaitu_camera_motion idx=305`
- [x] `songling_camera_motion_err idx=329`

说明：CSV 解耦重放只能验证匹配策略，不能替代真实 callback、队列和写盘压力测试。

## 建议实施顺序

### 阶段 A：先取得可信证据

1. [x] 修复 event rate/FPS 统计。
2. [x] 增加 CD callback、trigger、source lag、队列字节数监控。
3. [x] 将完整运行日志保存到 session（`session.log`，包含 recorder 建立前的启动日志和命令行）。

### 阶段 B：降低 event callback 负载

1. `--no-display` 时关闭 `PeriodicFrameGenerationAlgorithm`。
2. 使用有界 CD batch queue。
3. 将 trigger slicing 移至独立线程。
4. 使用完整/incomplete slice descriptor。

### 阶段 C：恢复同步活性

1. 实现 `CATCH_UP` 和 `RECOVERING`。
2. 批量清理历史数据。
3. 连续多个正确候选后恢复 pair。

### 阶段 D：解除写盘背压

1. enqueue 检查前置、减少复制。
2. HDF5 单 writer + 连续/分片格式实验。
3. 按完整 pair 和明确原因丢弃。

### 阶段 E：可选有损限流

1. ERC 参数实验。
2. Event 降采样实验。
3. 最后评估 GPU。

## 最终验收标准

- [ ] 正常采集 residual 稳定在微秒级，不输出整帧级错误 pair。
- [ ] 单侧缺帧只造成有限 gap，后续自动恢复。
- [ ] 高事件率持续超过实时处理能力时，系统主动丢弃明确区间，而不是无限处理历史数据。
- [ ] event 负载恢复后，系统能重新进入 `ALIGNED` 并继续保存。
- [ ] 不确定期间没有 pair 输出，EMA 不吸收离散相位。
- [ ] 所有 CD batch、slice、Sync、Recorder 丢弃均有计数、时间范围和原因。
- [ ] 15 分钟 1.7 Hz -> 5 Hz -> 10 Hz blinking 压力测试能够持续产生可解释数据。
- [ ] 若系统吞吐无法维持 30 pair/s，缺失应表现为明确 gap，而非错误匹配或静默停止记录。
