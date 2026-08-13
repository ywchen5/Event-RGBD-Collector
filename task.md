# Event-RGBD Collector 中期 Align 修复任务

## 当前目标

只处理采集运行到中期后出现的 RGB/event 错配、整帧级 residual，以及错误相位被 `deltaOrbToEvs_` 持续吸收的问题。

当前阶段不处理：

- Orbbec SDK、固件和画质参数调整。
- 曝光、增益、白平衡、亮度、清晰度和焦距问题。
- Recorder 性能优化、显示链路优化和大规模事件切片重构。
- 与 align 修复无直接关系的代码整理。

## 已确认的问题

- 正常状态下 `event_minus_rgb_mapped_us` 通常只有十几微秒。
- 中期单侧缺帧后会出现约 `±33333/±66666/±99999 us` 的整帧级 residual。
- 原逻辑会无条件生成最近时间戳 pair。
- 原逻辑会把错误 pair 的 residual 以 `DRIFT_ALPHA=0.1` 写回 `deltaOrbToEvs_`。
- 因此一次离散缺帧可能被错误解释为时钟漂移，并污染后续多帧对齐。

修复原则：

- trigger、frame index、sequence 和时间戳周期推进量共同判断运行期连续性。
- 超过匹配门限的候选不得生成 `SyncedPair`。
- 单侧缺帧时只丢弃无法匹配的数据，保留另一侧等待正确候选。
- 离散整帧相位错误不得进入时钟漂移 EMA。
- 启动期 `startupHostPhaseUs_` 和 `appliedRgbFrameOffset_` 保持不变，只负责启动相位。

## 1. 运行期匹配修复

修改位置：`SyncProcessor::syncLoop()`。

- [x] 移除无条件 nearest-timestamp 配对。
- [x] 使用两个队列的最旧候选进行匹配。
- [x] 设置最大匹配残差为半帧：`MATCH_TOLERANCE_US = 33333 / 2`。
- [x] residual 超过门限时不生成 pair。
- [x] event 时间明显落后时丢弃旧 event，保留当前 Orbbec 等待后续 event。
- [x] Orbbec 时间明显落后时丢弃旧 Orbbec，保留当前 event 等待后续 Orbbec。
- [x] 比较 Orbbec raw frame index、produced seq、设备 timestamp 的推进量。
- [x] 比较 event slice seq、trigger seq、event timestamp 的推进量。
- [x] 双方共同跨越相同周期时允许继续配对。
- [x] 增加错配拒绝计数和限频日志。
- [x] 状态日志增加 `Phase OrbDrop`、`Phase EvsDrop` 和 `Phase rejects`。

验收：人工删除任意一侧一帧后，只损失对应数据，下一正确周期恢复，不出现永久错一帧。

## 2. 时钟漂移保护

修改位置：`deltaOrbToEvs_` 更新逻辑。

- [x] 只有已经通过匹配门限的 pair 才可能更新 EMA。
- [x] 只有双方单周期连续时才允许更新 EMA。
- [x] 漂移样本残差限制为 `2000 us`。
- [x] 单次 `deltaOrbToEvs_` 更新限制为 `100 us`。
- [x] 一旦拒绝错配，冻结 EMA，等待连续 5 个正确 pair 后再恢复。
- [x] 记录 `Rejected drift samples` 和剩余恢复 pair 数。

验收：注入一帧或多帧缺失时，`deltaOrbToEvs_` 不产生约 `33/66/100 ms` 的相位迁移。

## 3. 已完成的离线验证

- [x] Release 配置编译通过。
- [x] 合成正常序列：不丢数据，最大 residual 为 `6 us`。
- [x] 合成 Orbbec 缺 1 帧：只丢 1 个旧 event，后续恢复。
- [x] 合成 event 缺 1 帧：只丢 1 个旧 Orbbec，后续恢复。
- [x] 合成单侧缺 3 帧：只丢对应 3 个另一侧候选，后续恢复。
- [x] 合成双方共同缺 3 帧：直接恢复配对，不产生额外单侧丢弃。
- [x] data811 九组 CSV 解耦重放：所有输出 pair 均小于半帧门限，最大 residual 为 `262 us`。

说明：CSV 解耦重放用于验证匹配策略，不能替代真实采集时的生产队列与到达顺序验证。

## 4. data811 回归锚点

- [x] `songling_arm_motion idx=1203`：Orbbec raw index 跳 2、event 跳 1，拒绝原错误 pair。
- [x] `songling_camera_motion idx=1429`：Orbbec 跨 3 周期、event 跨 2 周期，不再输出约 `-30008 us` 错误 pair。
- [x] `songling_mixed_motion idx=481`：event timestamp 跨 3 周期，不再输出约 `+66651 us` 错误 pair。
- [x] `songling_straight_arm_camera_motion_both idx=1696`：不再将高负载后的整帧残差写入 EMA。
- [x] `songling_straight_arm_camera_motion_rgbd_only idx=1537`：启动 offset 与运行期缺帧判断保持分离。
- [x] `xinghaitu_camera_motion idx=305`：event timestamp 跨 4 周期，不再输出约 `+99984 us` 错误 pair。
- [x] `songling_camera_motion_err idx=329`：约 `-33340 us` 的候选被拒绝，不进入 EMA。

以上勾选表示离线策略回归通过，仍需真实采集确认。

## 5. 下一步：真实采集验证

- [ ] 编译并记录当前 commit、Release 构建时间和运行参数。
- [ ] 分别采集静态、快速 blinking、快速相机运动和复杂背景运动短序列。
- [ ] 每组保存完整控制台日志和 `sync_timestamps.csv`。
- [ ] 检查 `Phase rejects` 发生时的 residual、丢弃方向和两侧周期推进量。
- [ ] 确认拒绝发生后最多 5 个正确 pair 内恢复稳定，且 EMA 在恢复窗口内保持冻结。
- [ ] 确认成功保存的 pair 不存在绝对值大于 `16666 us` 的 residual。
- [ ] 对每个异常点确认 `delta_orbbec_to_event_us` 没有整帧级跳变。
- [ ] 连续运行目标时长，确认不会因多次单侧缺帧形成长期错位。

## 最终验收标准

- [ ] 正常采集时 RGB/event residual 稳定在微秒级，不出现整帧级输出 pair。
- [ ] 单侧缺帧只造成有限数据丢弃，后续自动恢复正确相位。
- [ ] 双方共同缺帧不会引起额外相位变化。
- [ ] 所有超过门限的候选均被拒绝，并有明确的丢弃方向日志。
- [ ] `deltaOrbToEvs_` 只跟踪缓慢时钟漂移，不吸收离散 frame phase。
- [ ] data811 回归锚点和真实高负载采集均通过。
