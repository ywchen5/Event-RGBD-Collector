# Event RGBD Collector

Synchronized data collector for a Prophesee EVK4 event camera and an Orbbec
Femto Bolt RGBD camera.

The session layout, HDF5 schema, CSV fields and timestamp domains are described
in [DATA_FORMAT.md](DATA_FORMAT.md).

## Requirements

- CMake and a C++17 compiler
- OpenCV
- HDF5
- Metavision SDK 4.6
- OrbbecSDK under `thirdparty/OrbbecSDK`

On Windows, connect the Femto Bolt and register its metadata from an elevated
PowerShell opened at the project root:

```powershell
.\thirdparty\OrbbecSDK\shared\obsensor_metadata_win10.ps1 -op install_all
```

Ensure the OrbbecSDK and Metavision runtime libraries are available through the
system `PATH` before starting the collector.

## Build

Run from the project root.

### Windows

```powershell
cmake -S . -B build
cmake --build build --config Release
```

### Linux

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

## Configuration

Pass [`config/capture_config.json`](config/capture_config.json) with `--config`.
Changes take effect on the next start. Command-line options override matching
JSON settings. Use `1` for on and `0` for off.

| Section | Keys | Effect |
|---|---|---|
| `capture` | `store`, `display` | Enable recording and live preview independently. |
| `capture` | `output` | Session root. Relative paths resolve from the working directory. |
| `event.biases` | `bias_diff_on`, `bias_diff_off` | Contrast thresholds for brightening and darkening events. |
| `event.biases` | `bias_fo`, `bias_hpf`, `bias_refr` | Low-pass cutoff, high-pass cutoff and pixel refractory period. EVK4 bias values are offsets from factory settings. |
| `color` | `auto_exposure` | When enabled, the collector ignores both `exposure` and `gain`. |
| `color` | `exposure`, `gain` | Manual exposure in 100 us steps (`100` = 10 ms, `300` = 30 ms). Gain in 0.3 dB steps (0–80). |
| `color` | `auto_white_balance` | When enabled, the collector ignores `white_balance`. |
| `color` | `white_balance` | Manual color temperature, 2000–11000 K in 100 K steps. |
| `color` | `brightness`, `contrast` | Brightness (1–20) and contrast (1–99). |
| `color` | `saturation`, `sharpness` | Color saturation (1–255) and edge sharpening (1–40). |
| `color` | `power_line_frequency` | Flicker control. `0` off, `1` 50 Hz, `2` 60 Hz. |
| `color` | `hdr` | Enable RGB high dynamic range imaging to preserve detail in bright and dark areas. |

For fixed RGB settings, disable both automatic modes and specify all three
manual values. The tested Femto Bolt reports an exposure range of 1–300.
The collector rejects active integer settings outside the device's range or
step. Check `session.log` for `PROPERTY_MISMATCH` warnings. Property readbacks
describe device settings, not measured per-frame exposure.

## Run

Run from the project root. Recordings go to `capture.output` unless overridden
with `--output`.

### Windows

```powershell
.\build\Release\scanner_cpp_optim.exe --config .\config\capture_config.json
```

### Linux

```bash
./build/scanner_cpp_optim --config ./config/capture_config.json
```

Press `q`, `Esc`, or `Ctrl+C` to stop. The cameras and hardware trigger must be
restarted if the trigger stops during a run; in-process hardware
reinitialization is not supported.

## Output

Each recording creates a session directory containing synchronized RGB, depth,
event and timestamp data. Treat the generated CSV header as authoritative and
refer to [DATA_FORMAT.md](DATA_FORMAT.md) for field definitions.

## License

Developed by haoming-Yu at Zhejiang University and released under the MIT
license.
