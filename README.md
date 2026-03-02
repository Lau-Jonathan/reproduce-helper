<div align="center">

# 🔬 reproduce-helper

**Reproduce ML paper code in minutes, not days.**

[![PyPI version](https://img.shields.io/pypi/v/reproduce-helper.svg)](https://pypi.org/project/reproduce-helper/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-315%20passed-brightgreen.svg)](#testing)

*Automatically scan ML repos, resolve CUDA/PyTorch version hell, generate verified install scripts, and diagnose build failures.*

[Installation](#installation) · [Quick Start](#quick-start) · [Commands](#commands) · [Examples](#examples) · [FAQ](#faq)

</div>

---

## 😤 The Problem

You find a great ML paper on arXiv. You clone the code. Then you spend **hours or days** fighting:

- 🔴 `CUDA error: no kernel image is available for execution on the device`
- 🔴 `ERROR: Could not build wheels for flash-attn`
- 🔴 `RuntimeError: CUDA out of memory`
- 🔴 `ModuleNotFoundError: No module named 'mamba_ssm'`
- 🔴 Old `requirements.txt` with unpinned versions that no longer work together

**reproduce-helper** solves this. One command scans the repo, figures out the correct PyTorch + CUDA + extension versions, and generates a working install script.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔍 **Smart Scanning** | Parses `requirements.txt`, `environment.yml`, `setup.py`, `pyproject.toml` — even `## commented` deps |
| 🧩 **CUDA Extension Detection** | Auto-detects flash-attn, mamba-ssm, xformers, deepspeed, bitsandbytes, etc. |
| 🎯 **Known-Good Combos** | Database of 17+ verified PyTorch + CUDA + extension version combinations |
| 🕐 **Time-Anchored Resolution** | Uses git history to estimate when the code was written, then resolves PyPI versions from that era |
| 🐳 **Multi-Format Output** | Generates install scripts (`.sh`), Dockerfiles, requirements locks, conda YMLs |
| 🩺 **Error Diagnosis** | 18 pattern matchers for common CUDA, pip, compilation, and import errors |
| 🖥️ **Hardware-Aware** | Detects your GPU, driver, CUDA version and picks compatible packages |

## Installation

```bash
pip install reproduce-helper
```

Or install with optional LLM support for advanced error diagnosis:

```bash
pip install reproduce-helper[llm]
```

**Requirements:** Python 3.10+ (no GPU required for the tool itself)

## Quick Start

```bash
# 1. Clone any ML paper's code
git clone https://github.com/state-spaces/mamba && cd mamba

# 2. Scan — analyze deps, detect CUDA extensions, match versions
reproduce scan .

# 3. Generate — create a verified install script
reproduce generate .

# 4. Run the generated script
bash .reproduce/install.sh

# 5. If something goes wrong, diagnose the error
reproduce diagnose error.log
```

The generated `.reproduce/install.sh` handles everything in the right order:
1. Creates a virtual environment
2. Installs the correct PyTorch version with matching CUDA
3. Installs CUDA extensions (flash-attn, mamba-ssm, etc.) with compatible versions
4. Installs remaining dependencies

---

## Commands

### `reproduce scan` — Analyze a Repository

```bash
reproduce scan <path> [OPTIONS]
```

Scans the project and produces a comprehensive diagnostic report:

- **Hardware detection** — GPU model, compute capability, driver version, max CUDA
- **Config file parsing** — finds and parses all dependency files
- **Import scanning** — discovers what packages are actually used in the code
- **Dependency cleaning** — removes system packages, NVIDIA meta-packages, indirect deps
- **CUDA extension detection** — identifies packages that need CUDA compilation
- **Combo matching** — finds the best known-good version combination
- **Version resolution** (strict mode) — resolves exact package versions from PyPI

| Option | Description |
|--------|-------------|
| `--strict` | Enable time-anchored PyPI resolution for pinned versions |
| `--dev-date DATE` | Override development date (ISO 8601, e.g. `2023-06-15`) |
| `--no-time-constraint` | Skip time filtering, just get latest compatible versions |

**Example output:**

```
Step 1/5: Detecting hardware ...
  GPU: NVIDIA A100 80GB PCIe × 1, Driver 535.129.03, Max CUDA 12.2

Step 2/5: Parsing dependency config files ...
  Found: requirements.txt, setup.py

Step 3/5: Scanning Python imports ...
  Found 12 third-party imports

Step 4/5: Cleaning dependencies ...
  Core deps: 8, Removed: 3 (sys=1, nvidia=1, meta=1, indirect=0)

Step 5/5: Matching CUDA extensions ...
  CUDA extensions: flash-attn, mamba-ssm

┌─────────────────────────────────────────────────┐
│ Best Matching Combo                             │
│ flash-attn-2.7.3-torch2.5-cu121                │
│ Torch 2.5.1 | CUDA cu121 | Score: 92.5         │
│ Packages: flash-attn==2.7.3, torch==2.5.1      │
└─────────────────────────────────────────────────┘
```

### `reproduce generate` — Generate Install Script

```bash
reproduce generate <path> [OPTIONS]
```

Generates a verified install script or Dockerfile.

| Option | Description |
|--------|-------------|
| `--format shell` | Bash install script (default) |
| `--format dockerfile` | Dockerfile with NVIDIA CUDA base image |
| `--format conda` | Conda environment file |
| `--combo N` | Select a specific combo by index |
| `--strict` | Pin versions using PyPI time-anchored resolution |

**Examples:**

```bash
# Generate install script (default)
reproduce generate .
# → .reproduce/install.sh

# Generate Dockerfile
reproduce generate . --format dockerfile
# → .reproduce/Dockerfile

# Strict mode: pin all versions to when the code was written
reproduce generate . --strict
# → .reproduce/install.sh (with exact version pins like numpy==1.24.4)
```

### `reproduce diagnose` — Diagnose Build Errors

```bash
reproduce diagnose <error_log> [OPTIONS]
```

Analyzes error logs and provides actionable fix suggestions.

| Option | Description |
|--------|-------------|
| `--llm` | Use LLM for unrecognized errors (requires API key, coming soon) |

**Recognized error patterns (18 total):**

| Category | Patterns |
|----------|----------|
| **CUDA/GPU** | OOM, arch mismatch, driver too old, CUDA not available, NCCL errors |
| **Compilation** | nvcc not found, nvcc compile fail, GCC version mismatch, ninja missing, C++ build fail, wheel build fail |
| **pip/Package** | Version conflicts, no matching distribution, build isolation |
| **Import** | Module not found, symbol/shared library errors |
| **ML-Specific** | flash-attn build fail, mamba-ssm build fail, nvidia-smi not found |

**Example:**

```bash
# Save your failed build output
pip install flash-attn 2>&1 | tee build.log

# Diagnose it
reproduce diagnose build.log
```

```
┌─────────────────────────────────────────────────────────────────┐
│ Diagnosed Issues                                                │
├───┬──────────┬────────────────────────┬─────────────────────────┤
│ # │ Severity │ Pattern                │ Message                 │
├───┼──────────┼────────────────────────┼─────────────────────────┤
│ 1 │ ERROR    │ nvcc_compile_fail      │ CUDA compilation failed │
│ 2 │ ERROR    │ wheel_build_fail       │ Failed to build wheel   │
│   │          │                        │ for 'flash-attn'        │
└───┴──────────┴────────────────────────┴─────────────────────────┘

╭─ Suggested Fixes ──────────────────────────────────────────────╮
│ 1. Check CUDA toolkit version matches PyTorch. Ensure          │
│    CUDA_HOME is set.                                           │
│ 2. Try installing a pre-built wheel, or install build deps.    │
╰────────────────────────────────────────────────────────────────╯
```

### `reproduce export` — Export Environment

```bash
reproduce export <path> [OPTIONS]
```

Exports your current working environment for sharing.

| Format | Output |
|--------|--------|
| `dockerfile` | Dockerfile with full env (default) |
| `requirements` | `requirements-lock.txt` via `pip freeze` |
| `conda-yml` | `environment-lock.yml` via `conda env export` |
| `uv-lock` | Lock file via `uv pip freeze` |

```bash
# Export as locked requirements
reproduce export . --format requirements

# Export as Dockerfile
reproduce export . --format dockerfile
```

### `reproduce report-env` — Report Environment

```bash
reproduce report-env
```

Prints a detailed report of your hardware and software environment:

```
┌───────────────────────────────────────────────┐
│ GPU Information                               │
├───────┬───────────────────────┬───────┬───────┤
│ Index │ Name                  │ Mem   │ CC    │
├───────┼───────────────────────┼───────┼───────┤
│ 0     │ NVIDIA A100 80GB PCIe │ 81920 │ 8.0   │
└───────┴───────────────────────┴───────┴───────┘

┌───────────────────────────────────────────────┐
│ Software Environment                          │
├─────────────────────┬─────────────────────────┤
│ NVIDIA Driver       │ 535.129.03              │
│ Max CUDA            │ 12.2                    │
│ Python              │ 3.10.12                 │
│ PyTorch             │ 2.5.1+cu121             │
│ GCC                 │ 11.4.0                  │
└─────────────────────┴─────────────────────────┘
```

---

## Examples

### Example 1: Reproducing a Mamba/SSM Paper

```bash
git clone https://github.com/state-spaces/mamba && cd mamba

# Scan to understand what's needed
reproduce scan .
# → Detects: torch, mamba-ssm, causal-conv1d
# → Matches: mamba-ssm-2.2.4-torch2.5-cu121

# Generate install script
reproduce generate .
# → .reproduce/install.sh

# Review and run
cat .reproduce/install.sh
bash .reproduce/install.sh
```

### Example 2: Reproducing a Transformer + Flash-Attention Project

```bash
cd /path/to/transformer-paper

# Strict mode: pin versions to the development era
reproduce scan . --strict
# → Time anchor: 2023-06-01 → 2023-09-01 (from git history)
# → Resolves numpy==1.24.4, transformers==4.31.0, etc.

reproduce generate . --strict
# → install.sh with exact version pins

# Or generate as Docker for full isolation
reproduce generate . --format dockerfile --strict
# → Dockerfile based on nvidia/cuda:12.1.0-devel-ubuntu22.04
```

### Example 3: Diagnosing a Failed Build

```bash
# Your flash-attn install failed
pip install flash-attn 2>&1 | tee /tmp/build.log

# Get diagnosis
reproduce diagnose /tmp/build.log
# → Identifies: nvcc compile failure + wheel build failure
# → Suggests: install pre-built wheel, check CUDA_HOME
```

### Example 4: Sharing Your Working Environment

```bash
# You got the paper code working — share with your team
reproduce export . --format requirements
# → .reproduce/requirements-lock.txt (pip freeze snapshot)

reproduce export . --format dockerfile
# → .reproduce/Dockerfile (full reproducible container)
```

---

## Supported CUDA Extension Combos

reproduce-helper ships with a database of **17+ verified version combinations** for popular CUDA-dependent packages:

| Package | Versions | PyTorch | CUDA |
|---------|----------|---------|------|
| **flash-attn** | 2.3.6 – 2.7.3 | 2.1 – 2.5 | cu121, cu124 |
| **mamba-ssm** | 1.2.2 – 2.2.4 | 2.1 – 2.5 | cu121, cu124 |
| **causal-conv1d** | 1.2.0 – 1.5.0 | 2.1 – 2.5 | cu121, cu124 |
| **deepspeed** | 0.12.6 – 0.15.4 | 2.1 – 2.5 | cu121 |
| **xformers** | 0.0.27 – 0.0.28 | 2.4 – 2.5 | cu121 |
| **bitsandbytes** | 0.43.3 – 0.44.1 | 2.4 – 2.5 | cu121 |

The combo database is automatically consulted during `reproduce scan` and `reproduce generate`. The best matching combo is selected based on your GPU, driver, and project requirements.

---

## Architecture

```
src/reproduce_helper/
├── cli.py                     # Click CLI entry point
├── commands/
│   ├── scan_cmd.py            # Full scan pipeline (7-step)
│   ├── generate_cmd.py        # Script/Dockerfile generation
│   ├── diagnose_cmd.py        # Error log analysis
│   ├── export_cmd.py          # Environment export
│   └── report_cmd.py          # Hardware/software report
├── scanner/
│   ├── config_parser.py       # Parse requirements.txt, environment.yml, setup.py, pyproject.toml
│   ├── config_cleaner.py      # Filter system pkgs, NVIDIA meta-pkgs, duplicates
│   ├── import_scanner.py      # AST-based Python import analysis
│   ├── cuda_ext_detector.py   # Detect CUDA extensions from deps list
│   └── hardware_detector.py   # GPU, driver, CUDA detection via nvidia-smi
├── resolver/
│   ├── combo_matcher.py       # Match against known-good version combos
│   ├── time_anchor.py         # Estimate development date from git/file timestamps
│   └── pypi_resolver.py       # Async PyPI API version resolution
├── generator/
│   ├── script_gen.py          # Jinja2 install.sh template
│   └── dockerfile_gen.py      # Jinja2 Dockerfile template
├── diagnoser/
│   └── error_diagnoser.py     # 18 regex-based error pattern matchers
└── data/
    ├── known_combos.yaml      # Verified version combo database
    └── cuda_matrix.json       # PyTorch ↔ CUDA compatibility matrix
```

---

## FAQ

### Q: Does this tool require a GPU?

**No.** reproduce-helper runs on any machine. It detects GPU hardware if available, but works in CPU-only mode too (it will skip GPU-specific matching).

### Q: What config files does it understand?

- `requirements.txt` (including `## commented` lines)
- `environment.yml` / `environment.yaml` (conda)
- `setup.py` / `setup.cfg`
- `pyproject.toml` (PEP 621)

### Q: What does "strict mode" do?

Strict mode uses git history to estimate **when** the code was written, then queries PyPI to find exact package versions that existed at that time. This avoids "version drift" where newly released packages break old code.

### Q: Can I add my own known combos?

Not yet via config file, but the `known_combos.yaml` data file is easily extendable. PRs welcome!

### Q: How is this different from `pipreqs` / `pip-compile`?

- **pipreqs** only extracts import names → package names. It doesn't handle CUDA extensions, version conflicts, or generate correct install ordering.
- **pip-compile** resolves versions but doesn't understand the PyTorch/CUDA ecosystem or provide hardware-aware matching.
- **reproduce-helper** understands the full CUDA ecosystem: it knows that flash-attn 2.7.3 needs torch 2.5.1 + cu121, and generates scripts with the correct install order.

---

## Testing

```bash
git clone https://github.com/liuyuchen0322/reproduce-helper
cd reproduce-helper
pip install -e ".[dev]"
pytest
```

The test suite includes **315 tests** across 17 test files:

| Category | Tests | Description |
|----------|-------|-------------|
| Unit tests | 288 | Individual module testing |
| Grey/canary tests | 27 | End-to-end production-like scenarios |

---

## Contributing

Contributions are welcome! Areas where help is especially appreciated:

- 📦 **More known combos** — add verified version combinations to `known_combos.yaml`
- 🧪 **Error patterns** — add new patterns to `error_diagnoser.py`
- 🌐 **LLM integration** — implement the `--llm` flag for advanced diagnosis
- 📖 **Documentation** — improve examples, add tutorials

## License

[Apache-2.0](LICENSE) — free for commercial and academic use.
