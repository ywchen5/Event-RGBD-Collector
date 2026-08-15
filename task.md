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

### data814：阶段 A 监控确认生产端瓶颈

- [x] trigger 前约 `15.8 M events/s` 时 source lag 基本为 0。
- [x] 5 Hz blinking 阶段来源约 `16.24 M events/s`，只解码约 `27.83 trigger/s`，35 秒增加约 `2.43 s` lag。
- [x] 10 Hz blinking 阶段来源约 `18.64 M events/s`，只解码约 `19.89 trigger/s`，45 秒增加约 `15.27 s` lag。
- [x] 最终 source lag `19.66 s`，只保存 14 pair；保存 residual 为 `-8～+2 us`。
- [x] Recorder 写入 14、丢弃 0，slice queue 丢弃 0，排除 Recorder 和应用层 slice queue 为本次首要瓶颈。
- [x] trigger 激活后 CD callback 平均耗时由约 `4.6 us` 增至 `12～17 us`，当前逐事件复制和 trigger 双 vector 切分是主要新增负载。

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

阶段 B 前，`PeriodicFrameGenerationAlgorithm` 只用于 dashboard event 图像，但即使
`--no-display` 仍会在 CD callback 中处理全部事件；以下项目用于解除这一耦合。

- [x] 将是否生成 event preview 传入 `PropheseeProcessor`。
- [x] `--no-display` 时不创建 `PeriodicFrameGenerationAlgorithm`。
- [x] `--no-display` 时 CD callback 不调用 `frameGen.process_events()`。
- [x] 若需要显示，preview 只消费最新数据，允许独立丢帧。
- [ ] 评估使用支持多线程处理的 `CDFrameGenerator`，但不能让显示阻塞采集。
- [ ] 对比 preview 开/关时的 callback p95/p99、trigger rate 和 source lag。

当前 display 模式仍保留 `PeriodicFrameGenerationAlgorithm`，但已移到独立 preview worker。
dashboard 直接读取 preview，不再等待成功 `SyncedPair`；preview queue 只保留最新 chunk，
其丢弃不会影响 slicer/Recorder 数据完整性。

## 5. CD Batch 有界队列与独立切片线程

目标数据流：

```text
Metavision callback
    -> bounded CD batch queue
    -> EventSlicer thread
    -> bounded trigger-slice queue
    -> SyncProcessor
```

- [x] CD callback 只完成轻量批量复制、统计和入队，立即返回。
- [x] 不保存 SDK callback 的裸 `begin/end` 指针；事件内存由预分配 chunk 持有。
- [x] 使用固定的预分配 chunk/vector pool，避免为约 4～5 万个 SDK batch/s 分别分配 vector。
- [x] Trigger marker 与 CD chunk 放入统一输入队列；CD shedding 只替换 CD chunk 为 gap marker，绝不删除 trigger。
- [x] 在独立 slicer 线程中根据 trigger timestamp 形成 slice。
- [x] 替换每个 trigger 都构造 `sliceEvents + remaining` 的双 vector 全量复制。
- [x] 使用可复用 chunk；常规无未来事件时直接 move 整个 slice vector，仅复制极少量跨 trigger 尾部。
- [x] CD/trigger callback 的共享生产状态由同一 mutex 保护，不依赖它们一定在同一线程调用。
- [ ] 评估 Metavision `CameraStreamSlicer`；它可提供有限队列和时间/event-count 切片，但不是 trigger-to-trigger 的直接替代品。

Buffer 原则：

- 按覆盖时间或总字节数限制，而不是只按元素个数。
- [x] CD queue 按 `32 MiB` payload 限制，在 20M events/s、16 bytes/event 时约为 `100 ms`。
- [x] slice queue 限制为 10 个周期，不保留数秒历史数据。
- [x] 队列满时 callback 不等待消费者，优先把最旧 CD chunk 替换为明确 gap。

## 6. 完整 Slice 与主动 Event Shedding

默认使用完整性模式，不默认保存部分 event：

- [x] 扩展 `EventSliceData`：

```cpp
bool complete;
uint64_t inputEventCount;
uint64_t savedEventCount;
uint64_t droppedEventCount;
DropReason dropReason;
```

- [x] 每两个合法 trigger 始终生成一个 slice descriptor，允许 `events` 为空。
- [x] 只要区间内有 CD chunk/event 丢失，标记 `complete=false`。
- [x] incomplete slice 不生成可保存 pair；Sync 记录后拒绝该 slice，对应 RGB 由时间连续性逻辑淘汰。
- [x] 记录受影响 slice 的起止 trigger、timestamp、保存/丢失事件数和原因。
- [x] 队列满时快速丢弃旧 chunk，不能等待消费者腾出空间。
- [x] overload 解除后，下一完整 trigger 区间可以重新参与同步。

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

- [x] `DataRecorder::enqueue()` 先检查容量，再复制完整 event/RGBD payload。
- [x] enqueue 返回明确结果和 drop reason。
- [x] Recorder 过载时继续按完整 pair 丢弃。
- [x] 队列按总字节数限制并记录驻留内存，不只按 task 数量。
- [x] 减少 `pairFront_`、`pairQueue_`、main、Recorder 之间的 event vector 全量复制。
- [x] 使用 `shared_ptr<const EventBuffer>` 在 slicer、Sync 和 Recorder 间传递只读 event payload。
- [x] 将 4 个由 `g_hdf5Mutex` 串行化的 worker 改为一个明确的顺序 HDF5 writer，并复用 HDF5 compound type。
- [x] 增加 `RecorderPerf` 周期统计：文件/秒、event/秒、实际磁盘 MiB/s、总耗时
  avg/p95/p99/max、create/dataset/write/finalize 分段耗时、queue 深度和驻留字节峰值。
- [x] 默认使用无压缩 contiguous dataset，保持每 pair 一个 H5、字段和属性不变；可用
  `--hdf5-storage adaptive` 恢复原 gzip/chunk 策略做 A/B 对照。
- [x] 修复关闭顺序：先停止 Sync 产出，排空已经完成的 Sync pair，再停止相机并 flush Recorder。
- [x] 16 Hz blinking 压力测试验证 contiguous 文件可读且 H5/RGB/depth/CSV 均为 1709；
  无 HDF5 error，但 HDF5 稳态约 `22～26 files/s`、`176～219 MiB/s`，queue 达到 200/
  `1931 MiB` 并明确丢弃 145 pair，尚不能维持 30 pair/s。
- [x] 16 Hz 测试分段耗时确认瓶颈主要在 `dataset.write`（约 `33～40 ms`）；
  file create、dataset create、attributes/close 合计约 `3 ms`。
- [x] 补充 10 Hz contiguous 联合压力测试发现写盘会反向影响 Event 实时性：输入约
  `17.1～18.3 Mev/s` 时 slicer 仅维持约 `14.1～16.3 Mev/s`，最终 CD shed 2172 个 chunk/
  `141,027,049` events，`982/2003` slice incomplete。Recorder 本身 1016 accepted/written、
  drop 0，但这是上游 incomplete 限流后的结果，不能视为 30 pair/s 验收通过。
- [x] 随后相同负载 A/B 复测：contiguous 仅启动期 shed 9 chunks、1 incomplete，adaptive
  为 0 shed/0 incomplete，说明上一次 contiguous 大量 shedding 不是稳定必现；仍需通过线程/
  图像写入统计解释系统状态差异。
- [x] A/B 中 contiguous 实时约 `22～27 H5/s`，998 accepted、72 pair drop；adaptive 约
  `15～18 H5/s`，954 accepted、378 pair drop。两组 mean event 分别约 555K/572K，负载接近，
  contiguous 明显优于 adaptive，应继续作为 HDF5 默认模式。
- [x] 相机停止后的 backlog flush 达到 contiguous `96 H5/s / 543 MiB/s`、adaptive
  `39 H5/s / 273 MiB/s`，远高于实时阶段，说明活跃相机/Event/图像编码存在资源竞争，
  单纯磁盘顺序带宽不是唯一限制。
- [x] 增加 `ImagePerf` RGB/depth 分阶段写入统计；仅当 SDK 明确报告 MJPG，且首帧通过
  SOI/EOI、DQT/DHT、OpenCV 解码和分辨率校验时，直接保存原 JPEG bitstream；否则自动
  回退 decode + JPEG quality 95 re-encode。Depth 改为无损 PNG compression level 1。
- [x] 实拍验证 MJPG 直存：两组分别 1010/1079 帧全部 direct，fallback/invalid/error 为 0；
  JPEG 结构检查和首/中/尾解码通过，且 RGB/depth/H5/CSV 索引集合一致。
- [x] 给 Event callback/slicer 更高线程优先级，并降低有损 preview worker 优先级。
- [ ] 给 HDF5/image writer 更低优先级，验证过载时优先保住完整 event；Recorder 不足时
  应丢完整 pair，而不是先产生 incomplete slice。
- [ ] 使用相同 16 Hz 条件验证分片/连续 HDF5 是否能把单 pair 等效耗时降到 `<33.3 ms`。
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

1. [x] `--no-display` 时关闭 `PeriodicFrameGenerationAlgorithm`；display 时在独立可丢帧 worker 中保留。
2. [x] 使用预分配 chunk pool 和有界 CD queue。
3. [x] 将 trigger slicing 移至独立线程。
4. [x] 使用完整/incomplete slice descriptor。
5. [x] `CdEvent` 与 `Metavision::EventCD` 统一为同一16字节类型，slicer 使用
   `vector::insert` 批量追加整个 chunk，移除逐事件字段转换和 `push_back`。
6. [x] 增加 slicer bulk-copy chunk/event 数、复制速率、平均/最大耗时和线程占用统计。
7. [x] slice event buffer 初始预留12个 chunk，超出后按1.5倍增长，避免每个 chunk
   执行精确 `reserve` 导致同一 slice 内反复搬运已有事件。
8. [x] 完整 slice 的连续事件 buffer 通过 `shared_ptr<const CdEventBuffer>` 在
   Sync/PairQueue/Recorder 间只读共享；incomplete slice 只传递计数和 gap 元数据。
9. [x] 增加可安全跨 Recorder 生命周期回收的 slice buffer pool；常见路径继续零拷贝转移
   vector 所有权，边界切分路径保留 active buffer capacity，并记录 alloc/reuse/release/cache。
10. [x] Windows 下 CD/trigger callback 与 slicer 使用 `ABOVE_NORMAL`，有损 preview worker
    使用 `BELOW_NORMAL`；dashboard 记录 callback priority 设置结果。
11. [x] 无 SCP 实拍验收：`callback priority ok/try=2/2`；1260 个 slice 中 buffer
    allocation/growth 仅 133 次、reuse 1128 次；稳定窗口输入/复制约
    `18.08～18.38/18.07～18.39 Mev/s`，CD shed、丢失 event、incomplete slice 和
    slice queue drop 均为 0，source lag 最终 `-395 us`。

本次 buffer pool 将批量复制累计耗时由旧无 shedding 对照约 `15.6 ns/event` 降至
约 `5.8 ns/event`，buffer growth 相对 slice 数从约 100% 降至 10.6%，CD queue 峰值
降至 5 MiB。1258 组 RGB/depth/H5/CSV 索引一致、无缺号，同步 residual 最大 `14 us`。
该短测 Recorder 虽未丢 pair，但 HDF5 queue 已增长至 127 项/约 1.5 GiB，不能据此判定
长时间写盘已达到 30 pair/s。

data814 原全程 10 Hz blinking 回归显示输入约 `18.4 Mev/s` 时，旧 slicer 稳态只能消费约
`14.6 Mev/s`，`1455/1676` slice incomplete。批量复制和共享 buffer 优化后的
5 Hz -> 10 Hz 实拍中，输入/复制速率分别为 `18.129/18.133 Mev/s`，CD shed、丢失 event、
incomplete slice 和 slice queue drop 均为 0，source lag 保持 NORMAL。Event 处理阶段已满足
当前 Songling 需求；该次 `1008/2621` Recorder pair drop 明确来自 HDF5 写盘背压。

### 阶段 C：恢复同步活性

1. 实现 `CATCH_UP` 和 `RECOVERING`。
2. 批量清理历史数据。
3. 连续多个正确候选后恢复 pair。

### 阶段 D：解除写盘背压

1. [x] enqueue 检查前置、减少复制、按 count/bytes 双重限制队列。
2. [x] 单 HDF5 writer、contiguous 无压缩模式和分阶段性能统计。
3. [x] 按完整 pair 和明确原因丢弃。
4. [ ] 使用相同 blinking 条件实拍，对比默认 contiguous 与 `--hdf5-storage adaptive`。
5. [ ] 若单文件 contiguous 仍不能维持 30 pair/s，再实验连续/分片 HDF5 格式。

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
