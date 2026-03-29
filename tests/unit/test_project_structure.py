"""
Unit tests: verify required project directories and files exist.
Requirements: 9.1, 9.2, 9.3
"""

import os
import pytest

# Project root is two levels up from this file (tests/unit/)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def path(*parts):
    return os.path.join(ROOT, *parts)


# ── Directory existence ────────────────────────────────────────────────────────

@pytest.mark.parametrize("directory", ["data", "models", "results", "templates", "src"])
def test_required_directories_exist(directory):
    assert os.path.isdir(path(directory)), f"Missing required directory: {directory}/"


# ── File existence ─────────────────────────────────────────────────────────────

def test_readme_exists():
    assert os.path.isfile(path("README.md")), "README.md is missing"


def test_requirements_txt_exists():
    assert os.path.isfile(path("requirements.txt")), "requirements.txt is missing"


def test_class_names_module_exists():
    assert os.path.isfile(path("src", "class_names.py"))


def test_class_names_has_43_entries():
    import sys
    sys.path.insert(0, ROOT)
    from src.class_names import CLASS_NAMES
    assert len(CLASS_NAMES) == 43, f"Expected 43 classes, got {len(CLASS_NAMES)}"


def test_src_modules_exist():
    for module in ["preprocessor.py", "model.py", "trainer.py",
                   "evaluator.py", "predictor.py", "validator.py",
                   "webapp.py", "realtime.py", "main.py"]:
        assert os.path.isfile(path("src", module)), f"Missing src/{module}"


def test_templates_exist():
    for tmpl in ["index.html", "result.html"]:
        assert os.path.isfile(path("templates", tmpl)), f"Missing templates/{tmpl}"
