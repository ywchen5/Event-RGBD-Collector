# Event-RGBD 数据格式

## 目录结构

每次采集生成一个独立 session：

```text
session_YYYYMMDD_HHMMSS_<id>/
├── event/
│   ├── 000000.h5
│   ├── 000001.h5
│   └── ...
└── frame/
    ├── 000000_rgb.jpg
    ├── 000000_depth.png
    ├── 000001_rgb.jpg
    ├── 000001_depth.png
    ├── images.txt
    └── sync_timestamps.csv
```

相同六位数字前缀的 H5、RGB 和 depth 文件属于同一组数据。

## Event HDF5

文件名：`event/NNNNNN.h5`

每个文件包含一维 compound dataset：

```text
/events
```

| 字段 | 类型 | 含义 | 单位 |
|---|---|---|---|
| `x` | `uint16` | 事件横坐标 | pixel |
| `y` | `uint16` | 事件纵坐标 | pixel |
| `p` | `int16` | 事件极性，0 或 1 | - |
| `t` | `int64` | 事件时间戳 | us |

根目录属性：

| 属性 | 类型 | 含义 | 单位 |
|---|---|---|---|
| `start_ts` | `int64` | 事件切片起始时间 | us |
| `end_ts` | `int64` | 事件切片结束时间 | us |

`t`、`start_ts` 和 `end_ts` 均属于 Prophesee 设备时间域。

Python 读取示例：

```python
import h5py

with h5py.File("event/000123.h5", "r") as f:
    events = f["events"][:]
    start_ts = int(f.attrs["start_ts"])
    end_ts = int(f.attrs["end_ts"])
```

## RGB 图像

文件名：`frame/NNNNNN_rgb.jpg`

- 格式：JPEG
- 色彩顺序：使用 OpenCV 读取时为 BGR
- 默认分辨率：`1920 x 1080`
- 默认帧率：30fps

## Depth 图像

文件名：`frame/NNNNNN_depth.png`

- 格式：单通道 16-bit PNG
- 数据类型：`uint16`
- 图像内容：对齐到 RGB 坐标系的 depth
- 像素值：Orbbec raw depth unit

读取时应保留 16-bit：

```python
import cv2

depth = cv2.imread("frame/000123_depth.png", cv2.IMREAD_UNCHANGED)
```

## `images.txt`

每行格式：

```text
<filename> <timestamp_us> <timestamp_us>
```

示例：

```text
000123_rgb.jpg 45123456789 45123456789
000123_depth.png 45123456801 45123456801
```

RGB 行使用 RGB frame timestamp，depth 行使用 depth frame timestamp。二者均属于
Orbbec 设备时间域。

## `sync_timestamps.csv`

每行描述一组 RGB、depth 和 event 数据。

### 文件与序号

| 字段 | 含义 |
|---|---|
| `idx` | 文件编号，对应六位文件名前缀 |
| `seq_num` | 同步 pair 序号 |
| `rgb_file` | RGB 文件名 |
| `depth_file` | Depth 文件名 |
| `color_idx` | RGB frame SDK index |
| `depth_idx` | Depth frame SDK index |
| `raw_color_idx` | 对齐前 RGB frame SDK index |
| `raw_depth_idx` | 对齐前 depth frame SDK index |
| `orbbec_produced_seq` | Orbbec frame 软件序号 |
| `event_slice_seq` | Event slice 软件序号 |
| `event_trigger_start_seq` | 起始 trigger 序号 |
| `event_trigger_end_seq` | 结束 trigger 序号 |
| `event_count` | Event 数量 |
| `applied_rgb_frame_offset` | 启动时采用的 RGB frame offset |

### 主机时间

以下字段单位均为 us，属于当前采集进程的 monotonic host clock：

| 字段 | 含义 |
|---|---|
| `orbbec_host_arrival_us` | Orbbec frame 到达主机的时间 |
| `event_trigger_start_host_us` | 起始 trigger 到达主机的时间 |
| `event_trigger_end_host_us` | 结束 trigger 到达主机的时间 |
| `orbbec_host_minus_trigger_start_us` | Orbbec 到达时间减起始 trigger 到达时间 |
| `orbbec_host_minus_trigger_end_us` | Orbbec 到达时间减结束 trigger 到达时间 |

### 设备与映射时间

以下字段单位均为 us：

| 字段 | 含义 | 时间域 |
|---|---|---|
| `rgb_raw_ts_us` | RGB frame timestamp | Orbbec |
| `depth_raw_ts_us` | Depth frame timestamp | Orbbec |
| `rgb_mapped_event_ts_us` | 映射到 event 时间域的 RGB timestamp | Event |
| `depth_mapped_event_ts_us` | 映射到 event 时间域的 depth timestamp | Event |
| `event_start_ts_us` | Event slice 起始时间 | Prophesee |
| `event_end_ts_us` | Event slice 结束时间 | Prophesee |
| `delta_orbbec_to_event_us` | Orbbec 到 event 时间域的偏移量 | - |
| `event_minus_rgb_mapped_us` | Event 起始时间减映射后的 RGB 时间 | - |
| `depth_minus_rgb_raw_us` | Depth 时间减 RGB 时间 | - |
| `depth_minus_rgb_mapped_us` | 映射后的 depth 时间减 RGB 时间 | - |

CSV 读取示例：

```python
import pandas as pd

df = pd.read_csv("frame/sync_timestamps.csv")
df = df.sort_values("seq_num").reset_index(drop=True)
```

## 时间域

数据包含三种时间域：

| 时间域 | 对应数据 |
|---|---|
| Orbbec device clock | RGB、depth timestamp |
| Prophesee device clock | Event `t`、`start_ts`、`end_ts` |
| Host monotonic clock | `*_host_*_us` |

Orbbec timestamp 映射到 event 时间域后，才能与 event timestamp 直接比较。

## 校准参数

校准参数不包含在 session 目录中。进行重投影时，需要另外提供与该次采集对应的
RGB、depth 和 event 相机标定文件。

