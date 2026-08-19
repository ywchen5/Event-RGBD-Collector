# Collection Software for Event & RGBD Camera
This is a software for collecting data from event camera and RGBD camera.
We build the hardware with Prophesee EVK4 Event camera together with ORBBEC's Femote Bolt.

The session layout, HDF5 schema, CSV columns and timestamp domains are
documented in [DATA_FORMAT.md](DATA_FORMAT.md).

To install the software, please put ORBBEC-SDK in the thirdparty folder and install Prophesee's Metavision SDK 4.6 yourself.

Windows users must also register Orbbec metadata before running the collector. See `thirdparty/OrbbecSDK/shared/obsensor_metadata_win10.md` and run `thirdparty/OrbbecSDK/shared/obsensor_metadata_win10.ps1 -op install_all` from an elevated PowerShell after connecting the device.

The software is built with CMake. Any dependencies should be checked carefully before building.

The software doesn't support hardware re-initialization under one run. If the hardware trigger stopped, the system should also be re-run for correct initialization.

For now, the system proceed correctly under Ubuntu 20.04, if you encounter any corner cases, please contact me to fix it.

## Usage
```
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make
./scanner_cpp_optim --store /path/to/store (or none which causes the storage folder default to build folder)
```

## Declaration
This software is developed by haoming-Yu at Zhejiang University. The code is released under the MIT license.

```
Set-Location D:\ywchen\Event-RGBD-Collector\build\Release
$env:PATH="D:\ywchen\Event-RGBD-Collector\thirdparty\OrbbecSDK\bin;C:\Program Files\Prophesee\bin;C:\Program Files\Prophesee\third_party\bin;C:\Windows\System32;C:\Windows"
.\scanner_cpp_optim.exe --store --output D:\ywchen\data_out
```

To test a visual RGB/event timing offset without changing the raw timestamp
diagnostics, pass either a microsecond value or a frame count:

```powershell
.\scanner_cpp_optim.exe --store --output D:\ywchen\data_out --rgb-event-offset-frames 2
.\scanner_cpp_optim.exe --store --output D:\ywchen\data_out --rgb-event-offset-us 66666
```

Production capture settings are stored in
[`config/capture_config.json`](config/capture_config.json) and are read at
runtime. From `build\\Release`, run:

```powershell
Set-Location D:\ywchen\Event-RGBD-Collector\build\Release
$env:PATH="D:\ywchen\Event-RGBD-Collector\thirdparty\OrbbecSDK\bin;C:\Program Files\Prophesee\bin;C:\Program Files\Prophesee\third_party\bin;C:\Windows\System32;C:\Windows"
.\scanner_cpp_optim.exe --config ..\..\config\capture_config.json
```

Explicit command-line options override values from the JSON file. For example:

```powershell
.\scanner_cpp_optim.exe --config ..\..\config\capture_config.json --color-gain 30
```

Useful options:

- `--hdf5-workers 1|2|3|4` (default `4`; use `1` for conservative fallback or A/B tests)
- `--config PATH`
- `--store`, `--no-store`, `--display`, `--no-display`
- `--color-auto-exposure 0|1`
- `--color-exposure N`
- `--color-gain N`
- `--color-brightness N`
- `--color-auto-white-balance 0|1`
- `--color-white-balance N`
- `--color-sharpness N`
- `--color-saturation N`
- `--color-contrast N`
- `--color-auto-exposure-priority N`
- `--color-power-line-frequency N`
- `--color-hdr 0|1`
- `--color-format MJPG|BGR|RGB|YUYV|UYVY|NV12`

Use the startup log ranges and the read-back snapshot as the source of truth for
valid exposure/gain values on the connected Femto Bolt. On the current Femto
Bolt/SDK, `OB_PROP_COLOR_EXPOSURE_INT` reports `min=1 max=300 step=1`; this is
consistent with the SDK metadata convention that color exposure is usually in
100 us units, so `--color-exposure 100` is approximately 10 ms. Do not pass
microseconds directly: `--color-exposure 8000` is outside this range and reads
back as the previous/default value. A successful manual exposure setup should
log and later record:

```text
Color property snapshot after config: auto_exposure=0 exposure=100 ...
```

If a non-MJPG color format is unsupported, the SDK will report that during
initialization; use `MJPG` as the baseline.

`frame\sync_timestamps.csv` records the aligned/raw Orbbec frame indices,
software producer sequences, accepted Prophesee trigger/slice sequences, host
receipt times and mapped cross-camera timestamps. Its current 29-column schema
and field formulas are listed in [DATA_FORMAT.md](DATA_FORMAT.md).

Orbbec system/global timestamps, raw pre-align timestamps, frame metadata and
color-control snapshots are currently collected in memory for diagnostics but
are not yet persisted by `DataRecorder`. Always treat the CSV header generated
by the running binary as the authoritative schema.

If the program reports `Orbbec camera initialization failed: No device found`, first verify that Windows Device Manager sees the camera, then rerun the metadata registration script above. This error usually means the SDK cannot enumerate a connected device, not that the RGBD pipeline logic is broken.
