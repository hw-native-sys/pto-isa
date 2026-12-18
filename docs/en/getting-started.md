<p align="center">
  <img src="../figures/pto_logo.svg" alt="PTO Tile Lib" width="220" />
</p>

# Getting Started

This guide helps you set up and run the PTO ISA project. It covers two main scenarios:

1. **CPU Simulator** (Recommended for beginners) - Cross-platform support for macOS, Linux, and Windows
2. **NPU Environment** (Advanced) - Ascend A2/A3(910B/910C) on Linux with CANN toolkit

Choose the section that matches your needs. Most users should start with the CPU simulator.

---

## Part 1: CPU Simulator (Cross-Platform)

The CPU simulator is the easiest way to get started. It works on macOS, Linux, and Windows without requiring specialized hardware.

### Prerequisites

**Required:**
- Git
- Python `>= 3.11`
- CMake `>= 3.16`
- A C++ compiler with C++20 support (the `demos/cpu` and `tests/cpu` CMake builds switch to C++23 automatically on GCC >= 14):
  - Linux: GCC 13+ or Clang 15+ (the probe floor in `tests/run_cpu.py`; older toolchains fail early with `Could not find a suitable compiler`)
  - Native bfloat16 (`std::bfloat16_t`) requires a C++23 `<stdfloat>` toolchain satisfying `__cplusplus >= 202302L` and defining `__STDCPP_BFLOAT16_T__` (GCC >= 14 satisfies this; Clang 15+ has not been verified here), see `include/pto/common/type.hpp`
  - macOS: Xcode/AppleClang (or Homebrew LLVM)
  - Windows: Visual Studio 2022 Build Tools (MSVC)
- Python package: `numpy >= 1.22.0`, `ml_dtypes`, `en_dtypes` (dtypes packages are required for some specific tests only)

`tests/run_cpu.py` can install `numpy` automatically (unless you pass `--no-install`).

**Optional (for faster builds):**
- Ninja (CMake generator)
- Internet connection (CMake may fetch GoogleTest if not installed system-wide)

### OS-Specific Setup

#### macOS

Install Xcode Command Line Tools:

  ```bash
  xcode-select --install
  ```

Install dependencies (recommended via Homebrew):

  ```bash
  brew install cmake ninja python
  ```

If you don't use Homebrew, ensure `python3`, `cmake`, and a modern `clang++` are on `PATH`.

#### Linux (Ubuntu 20.04+)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build python3 python3-pip python3-venv git
```

#### Windows

Install the following:
- Git for Windows
- Python 3 (ensure it's on `PATH`)
- CMake
- Visual Studio 2022 Build Tools (Desktop development with C++)

Using `winget` (optional):

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.11 -e
winget install --id Kitware.CMake -e
winget install --id Microsoft.VisualStudio.2022.BuildTools -e
```

After installation, open a **Developer Command Prompt for VS 2022** (or ensure `cl.exe` is on `PATH`).

**Alternative: Manual compiler installation**

If you prefer not to use Visual Studio, you can manually install the GCC/Clang compiler through one of the following methods:
- [WinLibs](https://winlibs.com)
- [MSYS2](https://www.msys2.org)

After installation, add `{COMPILER_INSTALLATION_PATH}/bin` to `PATH` (verify with `gcc -v/clang -v` in PowerShell).

### Get The Code

```bash
git clone https://gitcode.com/cann/pto-isa.git
cd pto-isa
```

### Python Environment Setup

Create and activate a virtual environment:

**macOS / Linux:**

  ```bash
  python3 -m venv .venv-mkdocs
  source .venv-mkdocs/bin/activate
  python -m pip install -U pip
  python -m pip install numpy ml_dtypes en_dtypes
  ```

**Windows (PowerShell):**

  ```powershell
  py -3 -m venv .venv-mkdocs
  .\.venv-mkdocs\Scripts\Activate.ps1
  python -m pip install -U pip
  python -m pip install numpy ml_dtypes en_dtypes
  ```
Note: ml_dtypes and en_dtypes packages are required for specific tests only. Installing these packages on Windows might require building them from source code.

### Run CPU Simulator

Build and run all CPU ST test binaries under `tests/cpu/st`:

```bash
python3 tests/run_cpu.py --clean --verbose
```

**Common Options:**

Run a single testcase:

  ```bash
  python3 tests/run_cpu.py --testcase tadd
  ```

Run a specific gtest case:

  ```bash
  python3 tests/run_cpu.py --testcase tadd --gtest_filter 'TADDTest.*'
  ```

Build & run the GEMM demo:

  ```bash
  python3 tests/run_cpu.py --demo gemm --verbose
  ```

Build & run the Flash Attention demo:

  ```bash
  python3 tests/run_cpu.py --demo flash_attn --verbose
  ```

Build & run the MLA attention demo:

  ```bash
  python3 tests/run_cpu.py --demo mla --verbose
  ```

Run every registered CPU demo:

  ```bash
  python3 tests/run_cpu.py --demo all --verbose
  ```

> The demo list in `tests/run_cpu.py` is the source of truth (`gemm`, `flash_attn`, `mla`, `all`). The demos themselves are described in [demos/README.md](../../demos/README_en.md); the CPU ST suites, build flags and GTest notes are in [tests/README.md](../../tests/README_en.md). When writing your own CPU demo, read the Tile declaration convention in [docs/en/coding/Tile.md](coding/Tile.md), then the row-wise softmax and single-tile GEMM examples in [tutorial.md](coding/tutorial.md) §5/§6.

**Additional Options:**

Specify compiler path:

  ```bash
  python3 tests/run_cpu.py --cxx=/path/to/compiler
  ```

Print detailed logs:

  ```bash
  python3 tests/run_cpu.py --verbose
  ```

Delete build directory and rebuild:

  ```bash
  python3 tests/run_cpu.py --clean
  ```

Windows-specific (if needed):

  ```bash
  python3 tests/run_cpu.py --clean --generator "MinGW Makefiles" --cmake_prefix_path D:\gtest\
  ```

Set library path (Linux):

  ```bash
  export LD_LIBRARY_PATH=/path_to_compiler/lib64:$LD_LIBRARY_PATH
  ```

---

## Part 2: NPU Environment (Ascend A2/A3/A5, Linux Only)

This section is for users who need to run on Ascend NPU hardware or simulator. It requires a Linux environment and the Ascend CANN toolkit.

### Note

The root `README.md` keeps only the shortest onboarding path and the most common commands. For more complete run, test, and scripting details, see:

- [Test Guide](../../tests/README_en.md)
- [Documentation Build Guide](website.md)

### Prerequisites

**System Requirements:**
- Linux (Ubuntu 20.04+ recommended)
- Python >= 3.9.x
- GCC >= 7.3.0
- CMake >= 3.16.0

> **Note:** Python has announced that 3.7.x/3.8.x are EOL. CANN will soon stop supporting these versions. Please upgrade to Python >= 3.9.x.

**GoogleTest (required for unit tests):**

Download [GoogleTest 1.14.0](https://cann-3rd.obs.cn-north-4.myhuaweicloud.com/googletest/googletest-1.14.0.tar.gz) and install:

```bash
tar -xf googletest-1.14.0.tar.gz
cd googletest-1.14.0
mkdir temp && cd temp
cmake .. -DCMAKE_CXX_FLAGS="-fPIC"
make
sudo make install
```

> **No `sudo` / GoogleTest in a custom prefix:** If GoogleTest cannot be installed system-wide, install it under a custom prefix (e.g. `$HOME/pto-3rd`) and export `CMAKE_PREFIX_PATH` before building — CMake reads this environment variable natively, so no extra build flags are required:
>
> ```bash
> export CMAKE_PREFIX_PATH="$HOME/pto-3rd"
> python3 tests/script/run_st.py -r sim -v a5 -t tadd -g TADDTest.case_float_64x64_64x64_64x64_64x64
> ```
>
> Multiple prefixes are separated with semicolons (quote the whole value, e.g. `export CMAKE_PREFIX_PATH="$HOME/pto-3rd;/opt/gtest"`).

> **Important — compiler ABI must match bisheng:** The ST build (`tests/npu/[a2a3|a5]/src/st/CMakeLists.txt`) compiles kernels with **bisheng**, not the system `gcc`. If GoogleTest is built with a system `gcc` whose ABI differs from the GCC that bisheng wraps, the ST binary fails at link/load time with `undefined symbol` errors such as `__cxa_call_terminate`. Before building GoogleTest, run `bisheng -v` and `gcc -v`; if the reported GCC versions differ, either rebuild GoogleTest with the GCC that bisheng wraps (point `CMAKE_C_COMPILER`/`CMAKE_CXX_COMPILER` at it), or align the system `gcc` with bisheng as described in the "CANN Toolkit Installation" note below. The `-fPIC` flag is still required.
>
> **Note:** Python requires packages: os, numpy, ctypes, struct, copy, math, enum, ml_dtypes, en_dtypes, etc.
>
> If you installed GoogleTest with different flags (e.g., `-D_GLIBCXX_USE_CXX11_ABI=0`), you must update `tests/npu/[a2a3|a5]/src/st/CMakeLists.txt` accordingly by adding `add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)`.

**CANN Toolkit Installation**

- Ascend NPU driver and firmware (for hardware execution)
- CANN toolkit >= 8.5.0

> **Chip model and SoC code:** Ascend 910B corresponds to A2, Ascend 910C to A3, and Ascend 950 to A5. If `npu-smi info` cannot clearly identify an Ascend 910C, confirm the model using the machine-model identification guidance on the [CANN download page](https://www.hiascend.com/cann/download), then select the matching Toolkit/Ops package.

> **Important:** After installing the CANN toolkit, set up the environment variables by running:
>
> ```bash
> source /usr/local/Ascend/cann/bin/setenv.bash
> ```
>
> Then verify that the GCC version shown by bisheng is compatible with or matches the version shown by gcc:
>
> ```bash
> bisheng -v
> gcc -v
> ```
>
> If they differ, you can install a version of GCC that matches the version shown by gcc -v at the gcc path indicated by bisheng -v, or replace the default gcc with the version that matches what bisheng -v shows.

### Installation Options

#### Option 1: Quick Installation (Recommended)

For complete installation guidance including driver, firmware, and toolkit:

https://www.hiascend.com/cann/download

This method handles all dependencies automatically.

#### Option 2: Manual Installation

**Step 1: Install Driver and Firmware**

Required for running on actual NPU hardware (skip if only building or using simulator).

Installation guide: [NPU Driver and Firmware Installation Guide](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha002/softwareinst/instg/instg_0005.html?Mode=PmIns&InstallType=local&OS=openEuler&Software=cannToolKit)

**Step 2: Install CANN Toolkit**

Download the appropriate `Ascend-cann-toolkit_${cann_version}_linux-${arch}.run` installer from the [CANN download page](https://www.hiascend.com/cann/download).

Required version: CANN >= 8.5.0

```bash
# Make installer executable
chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run

# Install
./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --install --force --install-path=${install_path}
```

Parameters:
- `${cann_version}`: CANN toolkit version
- `${arch}`: CPU architecture (`aarch64` or `x86_64`)
- `${install_path}`: Installation path (optional)

Default paths:
- Root installation: `/usr/local/Ascend/cann`
- Non-root installation: `$HOME/Ascend/cann`

#### Option 3: One-Step Environment Setup Script

If you want to install the CANN toolkit, PTO ISA package, and GoogleTest all at once, use the project's built-in `install_pto.sh` script. It automatically detects whether the CANN toolkit is already installed: if it is, the PTO ISA package is installed directly; if not, provide the CANN toolkit installer path via the second argument.

```bash
chmod +x ./scripts/install_pto.sh
./scripts/install_pto.sh <cann_toolkit_install_path> [cann_toolkit_package_path]
```

Parameters:
- `<cann_toolkit_install_path>`: The CANN installation **root directory** (used to detect whether it is already installed), for example `/usr/local/Ascend` (root installation) or `$HOME/Ascend` (non-root installation). If the CANN toolkit is already installed, you may also pass the toolkit directory itself (for example `/usr/local/Ascend/cann`); the script detects it and normalizes it to its parent directory. If the toolkit is not yet installed, pass the root directory: this argument becomes the toolkit installer's `--install-path`, so passing the toolkit directory would cause a nested installation (for example `/usr/local/Ascend/cann/cann`).
- `[cann_toolkit_package_path]`: Path to the CANN toolkit installer package (optional; only required if the CANN toolkit is not yet installed)

### Environment Variables

Set up the CANN environment before running NPU tests:

**Root installation (default path):**

```bash
source /usr/local/Ascend/cann/bin/setenv.bash
```

**Non-root installation (default path):**

```bash
source $HOME/Ascend/cann/bin/setenv.bash
```

**Custom installation path:**

```bash
source ${install_path}/cann/bin/setenv.bash
```

### Download Source Code

```bash
git clone https://gitcode.com/cann/pto-isa.git
cd pto-isa
```

### Run NPU Tests

**Run a Single ST Test Case:**

  ```bash
  python3 tests/script/run_st.py -r [sim|npu] -v [a3|a5] [-a] -t [TEST_CASE] -g [GTEST_FILTER_CASE]
  ```

Note: The `a3` backend covers the A2/A3 family (`include/pto/npu/a2a3`) and `-a` is for running the ST test case in auto mode.

Examples:

  ```bash
  python3 tests/script/run_st.py -r npu -v a3 -t tmatmul -g TMATMULTest.case1
  python3 tests/script/run_st.py -r sim -v a5 -t tmatmul -g TMATMULTest.case1
  ```

**Run Recommended Test Suites:**

  ```bash
# Execute from project root directory
  chmod +x ./tests/run_st.sh
  ./tests/run_st.sh --a5 --npu --simple

# For simulator (increase file descriptor limit first)
ulimit -n 65536
./tests/run_st.sh --a3 --sim --all
  ```

**Run Full ST Tests:**

  ```bash
  chmod +x build.sh
  ./build.sh --run_all --a3 --sim
  ```

**Run Simplified ST Tests:**

  ```bash
  chmod +x build.sh
  ./build.sh --run_simple --a5 --npu

  # On a shared machine where only 1 card is available to you, pin the card count
  # (otherwise the script uses every visible NPU).
  ./build.sh --run_simple --a5 --npu --npu-count 1
  ```

**Packaging:**

  ```bash
  chmod +x build.sh
  ./build.sh --pkg
  ```

  After the build completes, the `.run` installer package is generated under `build_out/`.

**Installation:**

  Install via the `.run` self-extracting package. An install type is required (choose one):

  | Option | Description |
  |--------|-------------|
  | `--full` | Full installation: headers, libraries, test resources, and all content |
  | `--run` | Runtime installation: only libraries and dependencies needed at runtime |
  | `--devel` | Development installation: headers and libraries |

  ```bash
  # Full installation to default path (requires root)
  ./build_out/cann-pto-isa_*.run --full

  # Install to a custom path (no root required)
  ./build_out/cann-pto-isa_*.run --full --install-path=/your/install/path

  # Quiet install, skip interactive prompts (for CI/CD and non-interactive environments)
  ./build_out/cann-pto-isa_*.run --full --quiet

  # Runtime-only installation
  ./build_out/cann-pto-isa_*.run --run --install-path=/your/install/path

  # Development installation
  ./build_out/cann-pto-isa_*.run --devel --install-path=/your/install/path --quiet
  ```

  > **Troubleshooting: install fails with `Unrecognized flag : --full` (Makeself version 2.5.0)**
  >
  > This error comes from the `.run` self-extracting wrapper (Makeself 2.5.0), not from the installer
  > script. It means the makeself sources used when packaging the `.run` were NOT patched (only the
  > patched wrapper passes `--full/--run/--devel` through to the embedded installer). Two causes have
  > been reproduced in the wild, both in the `CANN_3RD_LIB_PATH` cache (default `third_party/`):
  >
  > 1. A stale unpatched `makeself/` dir in `CANN_3RD_LIB_PATH`: cann-cmake only checks that files
  >    exist and does not verify the patch state, so it reuses the old unpatched copy;
  > 2. A 0-byte `CANN_3RD_LIB_PATH/pkg/makeself-2.5.0.patch` (a failed download leaves an empty
  >    placeholder): `patch` "applies" the empty file with exit code 0, so the wrapper stays
  >    unpatched.
  >
  > Fix (root cause): remove both cache entries and rebuild:
  >
  > ```bash
  > rm -rf third_party/makeself third_party/pkg
  > ./build.sh --pkg
  > ```
  >
  > The regenerated `.run` accepts `--full/--run/--devel` as documented above.
  >
  > Emergency workaround (old unpatched packages only): the unpatched wrapper rejects `--full`, but
  > the embedded install.sh skips the first two `--` arguments, so two placeholder arguments can
  > absorb the skip and real options start parsing from the 3rd argument on:
  >
  > ```bash
  > ./cann-pto-isa_*.run --quiet --accept -- --1 --2 --full --install-path=/your/install/path
  > ```
  >
  > Note: this form works only for old unpatched packages; standard packages (patched wrapper) reject
  > placeholder arguments like `--1` — use the `--full` command above instead.

  Common install options:

  | Option | Description |
  |--------|-------------|
  | `--install-path=<path>` | Specify installation target directory |
  | `--quiet` | Quiet mode, skip interactive confirmation (for non-interactive environments) |
  | `--install-for-all` | Install for all users |
  | `--uninstall` | Uninstall the installed product |
  | `--upgrade` | Upgrade an existing installation |
  | `--version` | Query package version information |
  | `--pre-check` | Pre-install dependency check |

  For a full list of options:

  ```bash
  ./build_out/cann-pto-isa_*.run --help
  ```

---

## Next Steps

- For CPU development: Explore the demos under `demos/cpu` and test cases under `tests/cpu/`
- For NPU development: Review the test cases under `tests/npu/`
- Check the API documentation for detailed instruction usage
- Join the community for support and discussions
