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

Production capture settings are stored in
[`config/capture_config.json`](config/capture_config.json) and are read at
runtime. The default configuration fixes the event-camera biases together with
RGB exposure, gain, white balance and ISP parameters so they remain consistent
throughout a reconstruction sequence.

The output path is relative to the directory from which the program is
started. Edit the JSON file to change capture parameters or the output folder;
recompilation is not required.

## Run

Run from the project root so all documented paths remain relative and the
default output is written to `output/`.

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
