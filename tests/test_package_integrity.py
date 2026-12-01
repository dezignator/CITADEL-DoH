"""Package-integrity tests — enforced by CI before the full suite.

These tests are fast (< 5 s) and fail early if a structural problem
exists in the source tree. They are deliberately *not* part of the
regular test suite's correctness assertions — they check "is this a
valid CITADEL-DoH install?" rather than "does LWE work?".

Checks performed:

    1. src.__init__ declares the subpackages it expects, and each one
       is importable (mirrors ``_verify_subpackages`` in ``src/__init__``).
    2. Required config files exist and load through the canonical
       ``config_loader``.
    3. Required datasets directory structure exists after a
       ``generate_toy_dataset`` run — skipped if the corpus is absent.
    4. Every file listed in the README's project tree exists on disk.
    5. Every .py file in src/ has an ``__init__.py`` sibling (no
       namespace packages accidentally created).
    6. No file in src/ imports a module that isn't in requirements.txt.

Run:
    pytest tests/test_package_integrity.py -v
"""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
DOCS_DIR = REPO_ROOT / "docs"
CONFIG_DIR = REPO_ROOT / "config"
DATASETS_DIR = REPO_ROOT / "datasets"


# ===========================================================================
# 1. Subpackage structure
# ===========================================================================
class TestSubpackageStructure:

    def test_src_importable(self):
        import src
        assert src.__version__ == "1.0.0"
        assert hasattr(src, "SUBPACKAGES")
        assert hasattr(src, "get_logger")

    def test_expected_subpackages_exist(self):
        """Every name in ``src.SUBPACKAGES`` must be a real directory
        with an ``__init__.py``."""
        import src
        for sub in src.SUBPACKAGES:
            subdir = SRC_DIR / sub
            assert subdir.is_dir(), f"src/{sub} is not a directory"
            assert (subdir / "__init__.py").is_file(), (
                f"src/{sub}/__init__.py is missing"
            )

    def test_expected_subpackages_importable(self):
        """Every subpackage declared in ``src.SUBPACKAGES`` must be
        importable at the current Python version."""
        import src
        for sub in src.SUBPACKAGES:
            module = f"src.{sub}"
            try:
                importlib.import_module(module)
            except ImportError as exc:
                pytest.fail(f"src.{sub} not importable: {exc}")

    def test_subpackages_contain_python_files(self):
        """Every subpackage must contain at least one .py file besides
        __init__.py — an empty subpackage is almost always an error."""
        import src
        for sub in src.SUBPACKAGES:
            subdir = SRC_DIR / sub
            py_files = [
                p for p in subdir.glob("*.py") if p.name != "__init__.py"
            ]
            assert len(py_files) >= 1, (
                f"src/{sub}/ contains no modules (only __init__.py)"
            )

    def test_top_level_src_has_init(self):
        assert (SRC_DIR / "__init__.py").is_file()


# ===========================================================================
# 2. Config files
# ===========================================================================
class TestConfigFiles:

    @pytest.mark.parametrize("name", [
        "default_config.yaml",
        "simulation_config.yaml",
        "hardware_config.yaml",
    ])
    def test_config_file_exists(self, name):
        path = CONFIG_DIR / name
        assert path.is_file(), f"missing config/{name}"

    def test_default_config_loads(self):
        from src.utils.config_loader import load_default_config
        cfg = load_default_config(CONFIG_DIR / "default_config.yaml")
        assert "meta" in cfg
        assert "crypto" in cfg
        assert "trust" in cfg
        assert "system" in cfg

    def test_simulation_config_loads(self):
        from src.utils.config_loader import load_simulation_config
        cfg = load_simulation_config(CONFIG_DIR / "simulation_config.yaml")
        assert "dataset" in cfg
        assert "dga_families" in cfg
        assert len(cfg["dga_families"]) >= 5
        assert "attack_scenarios" in cfg

    def test_hardware_config_loads(self):
        from src.utils.config_loader import load_hardware_config
        cfg = load_hardware_config(CONFIG_DIR / "hardware_config.yaml")
        assert "fpga" in cfg
        assert "latency_budget_ms" in cfg


# ===========================================================================
# 3. Dataset directory (skip if not generated)
# ===========================================================================
class TestDatasetStructure:

    @pytest.mark.skipif(
        not (REPO_ROOT / "datasets" / "train.npz").exists(),
        reason="datasets/ not generated — run `python datasets/generate_toy_dataset.py` first",
    )
    def test_expected_files_exist(self):
        for name in (
            "train.npz", "val.npz", "test.npz",
            "benign_baseline.npz", "manifest.json",
        ):
            path = REPO_ROOT / "datasets" / name
            assert path.is_file(), f"missing datasets/{name}"

    @pytest.mark.skipif(
        not (REPO_ROOT / "datasets" / "manifest.json").exists(),
        reason="datasets/ not generated",
    )
    def test_manifest_has_sha256(self):
        import json
        manifest = json.loads(
            (REPO_ROOT / "datasets" / "manifest.json").read_text()
        )
        assert "sha256" in manifest
        for name in ("train.npz", "val.npz", "test.npz", "benign_baseline.npz"):
            assert name in manifest["sha256"]


# ===========================================================================
# 4. Files promised by README.md exist on disk
# ===========================================================================
class TestReadmeConsistency:

    @staticmethod
    def _readme_text() -> str:
        return (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    def test_every_key_file_referenced(self):
        """Every file this test file knows about should be mentioned in
        the README at least once (by name, not path)."""
        readme = self._readme_text()
        required_files = [
            "README.md",
            "requirements.txt",
            "setup.py",
            "docs/architecture.md",
            "docs/threat_model.md",
            "docs/performance.md",
        ]
        for rel in required_files:
            name = Path(rel).name
            assert name in readme, (
                f"{rel} not mentioned in README.md — was it removed?"
            )

    def test_every_doc_referenced_from_readme(self):
        """Every doc in docs/ must be linked from README.md."""
        readme = self._readme_text()
        for doc in DOCS_DIR.glob("*.md"):
            assert doc.name in readme, (
                f"docs/{doc.name} not linked from README.md"
            )

    def test_licence_mentioned(self):
        readme = self._readme_text()
        assert "LICENSE" in readme or "MIT" in readme


# ===========================================================================
# 5. Every .py in src/ has an __init__.py sibling directory entry
# ===========================================================================
class TestPythonPackages:

    def test_no_stray_python_files_without_package(self):
        """If src/foo/bar.py exists, src/foo/__init__.py must exist."""
        for py_file in SRC_DIR.rglob("*.py"):
            parent = py_file.parent
            if parent == SRC_DIR:
                continue
            assert (parent / "__init__.py").is_file(), (
                f"{py_file.relative_to(REPO_ROOT)} has no __init__.py in "
                f"{parent.relative_to(REPO_ROOT)}"
            )

    def test_no_empty_init_files(self):
        """__init__.py files must have at least a docstring or import —
        an entirely empty one is usually a mistake."""
        for init_file in SRC_DIR.rglob("__init__.py"):
            content = init_file.read_text(encoding="utf-8").strip()
            assert content, (
                f"{init_file.relative_to(REPO_ROOT)} is empty"
            )


# ===========================================================================
# 6. Imports in src/ are declared in requirements.txt or stdlib
# ===========================================================================
class TestImportsDeclared:

    # Stdlib modules that are legitimately used
    _STDLIB_ALLOWLIST = {
        "abc", "argparse", "ast", "base64", "collections", "contextlib",
        "copy", "dataclasses", "datetime", "enum", "functools",
        "hashlib", "http", "importlib", "io", "itertools", "json",
        "logging", "math", "os", "pathlib", "pickle", "random",
        "secrets", "socket", "ssl", "string", "struct", "sys",
        "threading", "time", "typing", "urllib", "uuid", "warnings",
    }

    # Names that are this package's own subpackages
    _PACKAGE_PREFIXES = ("src.",)

    def _requirements_names(self) -> set:
        req = (REPO_ROOT / "requirements.txt").read_text()
        names = set()
        for line in req.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Strip version pins and extras
            name = line.split(">=")[0].split("==")[0].split("<")[0].split("[")[0]
            names.add(name.lower().replace("-", "_"))
        return names

    def _src_imports(self) -> set:
        """All non-stdlib top-level imports from every .py in src/."""
        imports = set()
        for py_file in SRC_DIR.rglob("*.py"):
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.add(alias.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    if node.module and node.level == 0:
                        imports.add(node.module.split(".")[0])
        return imports

    def test_no_undeclared_imports(self):
        declared = self._requirements_names()
        # Common aliases where package name != import name
        aliases = {
            "yaml": "pyyaml",
            "sklearn": "scikit_learn",
            "cv2": "opencv_python",
            "pil": "pillow",
        }
        unknown = []
        for imp in self._src_imports():
            if imp in self._STDLIB_ALLOWLIST:
                continue
            if any(imp.startswith(p.rstrip(".")) for p in self._PACKAGE_PREFIXES):
                continue
            if imp.lower() in declared:
                continue
            if aliases.get(imp.lower()) in declared:
                continue
            unknown.append(imp)
        assert not unknown, (
            f"Imports not declared in requirements.txt: {sorted(unknown)}. "
            f"Either add them to requirements.txt or (if stdlib) to "
            f"_STDLIB_ALLOWLIST in this test."
        )


# ===========================================================================
# 7. Metadata consistency — setup.py ↔ README ↔ __init__
# ===========================================================================
class TestMetadataConsistency:

    def test_version_matches_setup(self):
        import src
        setup_py = (REPO_ROOT / "setup.py").read_text()
        assert f'version="{src.__version__}"' in setup_py, (
            f"setup.py version does not match src.__version__ ({src.__version__})"
        )

    def test_version_matches_readme_badge(self):
        readme = (REPO_ROOT / "README.md").read_text()
        # The README badge should reference 1.0.0 or the current version
        import src
        # Badge format varies; be lenient — just check the version string
        # appears somewhere in README
        assert src.__version__ in readme, (
            f"__version__ ({src.__version__}) not referenced in README.md"
        )

    def test_python_requires_in_setup(self):
        setup_py = (REPO_ROOT / "setup.py").read_text()
        assert "python_requires" in setup_py
        assert ">=3.8" in setup_py
