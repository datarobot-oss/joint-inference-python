# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The server, the interface, and the interpreters import in one direction only.

An interpreter can be swapped for one built elsewhere only if the server never
reaches into it and it reaches into nothing but the interface. Imports are read
from source, including ones nested in functions, so a lazy import cannot slip
past.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE = "jointfm_inference"
SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
INTERFACE = f"{PACKAGE}.interface"
INTERPRETERS = f"{PACKAGE}.interpreters"


def _module_name(path: Path, root: Path = SOURCE_ROOT) -> str:
    parts = path.relative_to(root).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_package(path: Path) -> bool:
    return path.name == "__init__.py"


def _imported_modules(path: Path, root: Path) -> set[str]:
    """Return every absolute module name ``path`` imports from this package."""
    module = _module_name(path, root)
    package = module if _is_package(path) else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                base = base[: len(base) - (node.level - 1)]
                target = ".".join([*base, node.module] if node.module else base)
            else:
                target = node.module or ""
            found.add(target)
            # ``from package import submodule`` imports the submodule too.
            found.update(f"{target}.{alias.name}" for alias in node.names)
    return {name for name in found if name == PACKAGE or name.startswith(f"{PACKAGE}.")}


def _within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(f"{prefix}.")


def _source_files() -> list[Path]:
    return sorted((SOURCE_ROOT / PACKAGE).rglob("*.py"))


def _interpreter_root(module: str) -> str | None:
    """Return ``jointfm_inference.interpreters.<generation>`` for an interpreter module."""
    parts = module.split(".")
    if _within(module, INTERPRETERS) and len(parts) > 2:
        return ".".join(parts[:3])
    return None


def _violations(path: Path, root: Path = SOURCE_ROOT) -> list[str]:
    module = _module_name(path, root)
    imported = _imported_modules(path, root)
    if _within(module, INTERFACE):
        allowed = lambda name: _within(name, INTERFACE)  # noqa: E731
    elif (own := _interpreter_root(module)) is not None:
        allowed = lambda name: (  # noqa: E731
            _within(name, INTERFACE) or _within(name, own) or name == INTERPRETERS
        )
    elif module == INTERPRETERS:
        allowed = lambda name: False  # noqa: E731
    else:
        allowed = lambda name: not _within(name, INTERPRETERS)  # noqa: E731
    # The package itself and its own parents are not edges.
    return sorted(
        name
        for name in imported
        if name != PACKAGE and not _within(module, name) and not allowed(name)
    )


def test_the_boundary_rules_see_every_layer() -> None:
    modules = {_module_name(path) for path in _source_files()}
    assert any(_within(name, INTERFACE) for name in modules)
    assert any(_interpreter_root(name) for name in modules)


@pytest.mark.parametrize(
    "path",
    _source_files(),
    ids=lambda path: str(path.relative_to(SOURCE_ROOT)),
)
def test_a_module_imports_only_across_allowed_boundaries(path: Path) -> None:
    assert _violations(path) == [], (
        f"{_module_name(path)} crosses a layer boundary: the interface imports only "
        "itself, an interpreter imports only the interface and itself, and the "
        "server never imports an interpreter"
    )


def test_a_lazy_import_of_an_interpreter_from_the_server_is_caught(
    tmp_path: Path,
) -> None:
    fake_root = tmp_path / "src"
    leaky = fake_root / PACKAGE / "model" / "leaky.py"
    leaky.parent.mkdir(parents=True)
    leaky.write_text(
        "def build():\n"
        "    from jointfm_inference.interpreters.jointfm_1 import backend\n"
        "    return backend\n",
        encoding="utf-8",
    )
    assert _violations(leaky, fake_root) == [
        f"{INTERPRETERS}.jointfm_1",
        f"{INTERPRETERS}.jointfm_1.backend",
    ]
