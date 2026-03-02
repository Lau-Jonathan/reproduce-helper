# reproduce-helper

> Reproduce ML paper code in minutes, not days.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

A CLI tool that helps ML researchers reproduce paper code by:

- **Scanning** repositories to diagnose dependency issues, CUDA mismatches, and missing packages
- **Generating** verified install scripts with correct package ordering and CUDA matching
- **Diagnosing** common errors with rule-based + optional LLM-assisted analysis
- **Exporting** reproducible environments as Dockerfiles, lock files, or offline bundles

## Installation

```bash
pip install reproduce-helper          # Basic (fully offline-capable)
pip install reproduce-helper[llm]     # With optional LLM support
```

## Quick Start

```bash
git clone https://github.com/author/paper-code && cd paper-code

reproduce scan .               # Diagnose: what to install, CUDA match, risks
reproduce generate .           # Generate: setup.sh with annotated decisions
reproduce diagnose error.log   # Fix: rule-based + optional LLM diagnosis
reproduce export               # Share: Dockerfile / lock file / offline bundle
```

## License

Apache-2.0
