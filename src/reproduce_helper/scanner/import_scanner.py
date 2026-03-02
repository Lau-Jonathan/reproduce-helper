"""AST-based import scanner for Python source files."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

# ── Import name → PyPI package name mapping ────────────────────────────────
# Only ML/scientific packages that differ from import name.
IMPORT_TO_PACKAGE: dict[str, str] = {
    "cv2": "opencv-python",
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "attr": "attrs",
    "git": "gitpython",
    "serial": "pyserial",
    "usb": "pyusb",
    "wx": "wxpython",
    "Crypto": "pycryptodome",
    "jose": "python-jose",
    "jwt": "pyjwt",
    "lxml": "lxml",
    "magic": "python-magic",
    "Bio": "biopython",
    "skimage": "scikit-image",
    "mpl_toolkits": "matplotlib",
    "plt": "matplotlib",
    "sns": "seaborn",
    "pd": "pandas",
    "np": "numpy",
    "tf": "tensorflow",
    "ops": "tensorflow",
    "keras": "keras",
    "lightning": "pytorch-lightning",
    "pl": "pytorch-lightning",
    "torchvision": "torchvision",
    "torchaudio": "torchaudio",
    "transformers": "transformers",
    "datasets": "datasets",
    "tokenizers": "tokenizers",
    "accelerate": "accelerate",
    "peft": "peft",
    "bitsandbytes": "bitsandbytes",
    "xformers": "xformers",
    "flash_attn": "flash-attn",
    "mamba_ssm": "mamba-ssm",
    "causal_conv1d": "causal-conv1d",
    "deepspeed": "deepspeed",
    "apex": "apex",
    "triton": "triton",
    "einops": "einops",
    "timm": "timm",
    "mmcv": "mmcv",
    "mmdet": "mmdet",
    "mmseg": "mmseg",
    "mmengine": "mmengine",
    "detectron2": "detectron2",
    "wandb": "wandb",
    "mlflow": "mlflow",
    "neptune": "neptune",
    "comet_ml": "comet-ml",
    "hydra": "hydra-core",
    "omegaconf": "omegaconf",
    "tqdm": "tqdm",
    "rich": "rich",
    "click": "click",
    "typer": "typer",
    "fastapi": "fastapi",
    "uvicorn": "uvicorn",
    "starlette": "starlette",
    "gradio": "gradio",
    "streamlit": "streamlit",
    "flask": "flask",
    "django": "django",
    "httpx": "httpx",
    "aiohttp": "aiohttp",
    "requests": "requests",
    "urllib3": "urllib3",
    "dotenv": "python-dotenv",
    "jieba": "jieba",
    "spacy": "spacy",
    "nltk": "nltk",
    "rouge_score": "rouge-score",
    "sacrebleu": "sacrebleu",
    "evaluate": "evaluate",
    "sentencepiece": "sentencepiece",
    "tiktoken": "tiktoken",
    "safetensors": "safetensors",
    "huggingface_hub": "huggingface-hub",
}

# Standard library top-level modules (Python 3.10+).  We exclude these from results.
_STDLIB_MODULES: set[str] = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else {
    "abc", "argparse", "ast", "asyncio", "base64", "bisect", "builtins",
    "calendar", "cmath", "collections", "configparser", "contextlib", "copy",
    "csv", "ctypes", "dataclasses", "datetime", "decimal", "difflib", "dis",
    "email", "enum", "errno", "faulthandler", "fileinput", "fnmatch",
    "fractions", "ftplib", "functools", "gc", "getpass", "gettext", "glob",
    "gzip", "hashlib", "heapq", "hmac", "html", "http", "imaplib", "importlib",
    "inspect", "io", "itertools", "json", "keyword", "linecache", "locale",
    "logging", "lzma", "mailbox", "marshal", "math", "mimetypes", "mmap",
    "multiprocessing", "numbers", "operator", "os", "pathlib", "pdb", "pickle",
    "pkgutil", "platform", "plistlib", "pprint", "profile", "pstats", "py_compile",
    "queue", "random", "re", "readline", "reprlib", "resource", "rlcompleter",
    "sched", "secrets", "select", "shelve", "shlex", "shutil", "signal", "site",
    "smtplib", "socket", "socketserver", "sqlite3", "ssl", "stat", "statistics",
    "string", "struct", "subprocess", "sys", "sysconfig", "syslog", "tarfile",
    "tempfile", "test", "textwrap", "threading", "time", "timeit", "token",
    "tokenize", "trace", "traceback", "tracemalloc", "tty", "turtle", "types",
    "typing", "unicodedata", "unittest", "urllib", "uuid", "venv", "warnings",
    "wave", "weakref", "webbrowser", "xml", "xmlrpc", "zipfile", "zipimport",
    "zlib", "_thread", "__future__", "concurrent", "distutils",
}


def _normalize_import(name: str) -> str:
    """Normalize an import name to a pip package name."""
    return IMPORT_TO_PACKAGE.get(name, name.replace("_", "-"))


def scan_imports(project_path: str | Path) -> tuple[set[str], list[str]]:
    """Scan all .py files in a project for import statements.

    Returns:
        (imported_packages, missing_from_config)
        - imported_packages: normalized set of pip package names
        - missing_from_config: list of messages about potential missing deps
          (intended for the report)
    """
    root = Path(project_path)
    top_level_imports: set[str] = set()

    py_files = list(root.rglob("*.py"))
    # Exclude common non-project dirs
    exclude_dirs = {".git", "__pycache__", ".eggs", "node_modules", ".venv", "venv", "env",
                    "build", "dist", ".tox", ".nox"}
    py_files = [
        f for f in py_files
        if not any(part in exclude_dirs for part in f.parts)
    ]

    for py_file in py_files:
        try:
            source = py_file.read_text(errors="replace")
            tree = ast.parse(source, filename=str(py_file))
        except (SyntaxError, ValueError):
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in _STDLIB_MODULES:
                        top_level_imports.add(top)
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.level == 0:  # absolute import only
                    top = node.module.split(".")[0]
                    if top not in _STDLIB_MODULES:
                        top_level_imports.add(top)

    # Normalize to pip package names
    normalized: set[str] = set()
    for imp in top_level_imports:
        normalized.add(_normalize_import(imp))

    return normalized, []
