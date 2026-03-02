"""Tests for the error diagnoser module."""

from __future__ import annotations

import pytest

from reproduce_helper.diagnoser.error_diagnoser import (
    Diagnosis,
    DiagnosisReport,
    diagnose_error_log,
    ERROR_PATTERNS,
)


# ── DiagnosisReport dataclass ────────────────────────────────────────────────

class TestDiagnosisReport:
    def test_empty_report_has_no_errors(self):
        r = DiagnosisReport()
        assert not r.has_errors
        assert r.diagnoses == []
        assert r.unmatched_errors == []

    def test_has_errors_true_when_error_present(self):
        r = DiagnosisReport(diagnoses=[
            Diagnosis(pattern_name="test", severity="error", message="boom"),
        ])
        assert r.has_errors

    def test_has_errors_false_for_warnings_only(self):
        r = DiagnosisReport(diagnoses=[
            Diagnosis(pattern_name="test", severity="warning", message="hmm"),
        ])
        assert not r.has_errors


# ── Pattern matching: CUDA / GPU ─────────────────────────────────────────────

class TestCudaPatterns:
    def test_cuda_oom(self):
        log = "CUDA out of memory. Tried to allocate 2.00 GiB"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "cuda_oom" for d in report.diagnoses)
        d = next(d for d in report.diagnoses if d.pattern_name == "cuda_oom")
        assert "2.00 GiB" in d.message
        assert d.severity == "error"

    def test_cuda_oom_different_size(self):
        log = "CUDA out of memory. Tried to allocate 512.00 MiB"
        report = diagnose_error_log(log)
        d = next(d for d in report.diagnoses if d.pattern_name == "cuda_oom")
        assert "512.00 MiB" in d.message

    def test_cuda_arch_mismatch(self):
        log = "CUDA error: no kernel image is available for execution on the device"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "cuda_arch_mismatch" for d in report.diagnoses)

    def test_cuda_driver_too_old(self):
        log = "RuntimeError: CUDA driver version is insufficient for CUDA runtime version"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "cuda_driver_too_old" for d in report.diagnoses)

    def test_cuda_not_available_assertion(self):
        log = "AssertionError: Torch not compiled with CUDA enabled"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "cuda_not_available" for d in report.diagnoses)

    def test_cuda_not_available_is_available(self):
        log = "torch.cuda.is_available() returns False"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "cuda_not_available" for d in report.diagnoses)

    def test_nccl_error(self):
        log = "RuntimeError: NCCL error in: some_operation"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "nccl_error" for d in report.diagnoses)


# ── Pattern matching: Compilation ────────────────────────────────────────────

class TestCompilationPatterns:
    def test_nvcc_not_found(self):
        log = "/bin/sh: nvcc: not found"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "nvcc_not_found" for d in report.diagnoses)

    def test_gcc_version_mismatch(self):
        log = '#error -- unsupported GNU version! gcc versions later than 11 are not supported!'
        report = diagnose_error_log(log)
        matches = [d for d in report.diagnoses if d.pattern_name == "gcc_version_mismatch"]
        assert len(matches) >= 1
        assert "11" in matches[0].message

    def test_ninja_not_found(self):
        log = "RuntimeError: ninja build system not found"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "ninja_not_found" for d in report.diagnoses)

    def test_cpp_compilation_error(self):
        log = "error: command 'gcc' failed with exit status 1"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "cpp_compilation_error" for d in report.diagnoses)

    def test_nvcc_compile_fail(self):
        log = "error: command '/usr/local/cuda-12.1/bin/nvcc' failed with exit code 1"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "nvcc_compile_fail" for d in report.diagnoses)

    def test_nvcc_compile_fail_alt_path(self):
        log = "error: command '/usr/bin/nvcc' failed with exit code 2"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "nvcc_compile_fail" for d in report.diagnoses)


# ── Pattern matching: pip / package ──────────────────────────────────────────

class TestPipPatterns:
    def test_version_conflict(self):
        log = "ERROR: pip's dependency resolver does not currently support"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "version_conflict" for d in report.diagnoses)

    def test_no_matching_distribution(self):
        log = "ERROR: No matching distribution found for flash-attn==2.7.0"
        report = diagnose_error_log(log)
        matches = [d for d in report.diagnoses if d.pattern_name == "no_matching_distribution"]
        assert len(matches) >= 1
        assert "flash-attn==2.7.0" in matches[0].message

    def test_build_isolation(self):
        log = "Hint: Try using --no-build-isolation to fix this."
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "build_isolation_failure" for d in report.diagnoses)


# ── Pattern matching: Import errors ──────────────────────────────────────────

class TestImportPatterns:
    def test_module_not_found(self):
        log = "ModuleNotFoundError: No module named 'flash_attn'"
        report = diagnose_error_log(log)
        matches = [d for d in report.diagnoses if d.pattern_name == "module_not_found"]
        assert len(matches) >= 1
        assert "flash_attn" in matches[0].message

    def test_symbol_not_found(self):
        log = "ImportError: /lib/libcudart.so.12: undefined symbol: __cudaRegisterFatBinaryEnd"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "symbol_not_found" for d in report.diagnoses)

    def test_shared_object(self):
        log = "ImportError: cannot open shared object file libcudnn.so.8"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "symbol_not_found" for d in report.diagnoses)


# ── Pattern matching: CUDA ext specific ──────────────────────────────────────

class TestCudaExtPatterns:
    def test_flash_attn_build_fail(self):
        log = "Building wheel for flash-attn (setup.py) ... error"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "flash_attn_build_fail" for d in report.diagnoses)

    def test_mamba_build_fail(self):
        log = "mamba_ssm/ops/selective_scan_interface.py error during install"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "mamba_build_fail" for d in report.diagnoses)

    def test_causal_conv1d_fail(self):
        log = "Failed building wheel for causal-conv1d. Error code 1."
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "mamba_build_fail" for d in report.diagnoses)

    def test_wheel_build_fail(self):
        log = "ERROR: Could not build wheels for mamba-ssm, which is required to install"
        report = diagnose_error_log(log)
        matches = [d for d in report.diagnoses if d.pattern_name == "wheel_build_fail"]
        assert len(matches) >= 1
        assert "mamba-ssm" in matches[0].message

    def test_nvidia_smi_not_found(self):
        log = "nvidia-smi: command not found"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "nvidia_smi_not_found" for d in report.diagnoses)

    def test_nvidia_smi_not_found_alt(self):
        log = "bash: nvidia-smi: not found"
        report = diagnose_error_log(log)
        assert any(d.pattern_name == "nvidia_smi_not_found" for d in report.diagnoses)


# ── Multi-error log ─────────────────────────────────────────────────────────

class TestMultiError:
    def test_multiple_patterns_in_same_log(self):
        log = """
CUDA out of memory. Tried to allocate 4.00 GiB
ModuleNotFoundError: No module named 'flash_attn'
RuntimeError: NCCL error
"""
        report = diagnose_error_log(log)
        names = {d.pattern_name for d in report.diagnoses}
        assert "cuda_oom" in names
        assert "module_not_found" in names
        assert "nccl_error" in names
        assert report.has_errors

    def test_empty_log(self):
        report = diagnose_error_log("")
        assert len(report.diagnoses) == 0
        assert len(report.unmatched_errors) == 0

    def test_no_errors_in_clean_log(self):
        log = "Successfully installed torch-2.1.0\neverything works!"
        report = diagnose_error_log(log)
        assert len(report.diagnoses) == 0


# ── Unmatched errors ─────────────────────────────────────────────────────────

class TestUnmatched:
    def test_unmatched_error_lines_collected(self):
        log = "SomeVeryCustomError: This is not a known pattern at all for sure"
        report = diagnose_error_log(log)
        assert len(report.unmatched_errors) >= 1

    def test_unmatched_capped_at_10(self):
        lines = [f"CustomError #{i}: weird problem {i}" for i in range(20)]
        log = "\n".join(lines)
        report = diagnose_error_log(log)
        assert len(report.unmatched_errors) <= 10

    def test_very_short_lines_ignored(self):
        log = "error:"  # only 6 chars, should be filtered out (< 10)
        report = diagnose_error_log(log)
        assert len(report.unmatched_errors) == 0


# ── Diagnosis dataclass ─────────────────────────────────────────────────────

class TestDiagnosisDataclass:
    def test_default_values(self):
        d = Diagnosis(pattern_name="test")
        assert d.severity == "error"
        assert d.message == ""
        assert d.suggestion == ""
        assert d.matched_text == ""
