# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The import rules of the package layout, read from each module's import statements."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[3] / "src" / "nemotron_voice_agent"
FRAMEWORKS = ("pipecat", "livekit")


def imports(folder: Path) -> list[tuple[str, str]]:
    """Return each import and its source file, resolving relative imports and names imported from packages."""
    found = []
    for path in sorted(folder.rglob("*.py")):
        relative = path.relative_to(PACKAGE)
        file = str(relative)
        package = ".".join((PACKAGE.name, *relative.parent.parts))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                found += [(file, alias.name) for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                module = resolve_name("." * node.level + (node.module or ""), package)
                found += [(file, f"{module}.{alias.name}") for alias in node.names]
    return found


def within(name: str, package: str) -> bool:
    """Return whether ``name`` is ``package`` or one of its modules."""
    return name == package or name.startswith(package + ".")


@pytest.mark.parametrize("neutral", ("core", "sidecars"))
def test_a_framework_neutral_package_imports_no_framework(neutral):
    """Core and sidecar code import neither Pipecat nor LiveKit."""
    framework_packages = [*FRAMEWORKS, *(f"nemotron_voice_agent.{name}" for name in FRAMEWORKS)]
    crossing = [
        (file, name) for file, name in imports(PACKAGE / neutral) if any(within(name, p) for p in framework_packages)
    ]
    assert crossing == []


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_a_framework_imports_no_other_framework(framework):
    """Pipecat code never imports LiveKit, and LiveKit code never imports Pipecat."""
    others = [name for name in FRAMEWORKS if name != framework]
    packages = [*others, *(f"nemotron_voice_agent.{name}" for name in others)]
    crossing = [(file, name) for file, name in imports(PACKAGE / framework) if any(within(name, p) for p in packages)]
    assert crossing == []


@pytest.mark.parametrize("framework", FRAMEWORKS)
@pytest.mark.parametrize("layer", ("runtime", "shared"))
def test_a_framework_layer_imports_no_example(framework, layer):
    """Runtime and shared code must be independent of the framework's examples."""
    examples = f"nemotron_voice_agent.{framework}.examples"
    crossing = [(file, name) for file, name in imports(PACKAGE / framework / layer) if within(name, examples)]
    assert crossing == []


@pytest.mark.parametrize("framework", FRAMEWORKS)
def test_an_example_imports_no_sibling_example(framework):
    """An example can import its own modules, with sibling providers loaded through the registry."""
    examples = f"nemotron_voice_agent.{framework}.examples"
    crossing = []
    for folder in sorted((PACKAGE / framework / "examples").iterdir()):
        if not folder.is_dir():
            continue
        own = f"{examples}.{folder.name}"
        crossing.extend(
            (file, name) for file, name in imports(folder) if name.startswith(f"{examples}.") and not within(name, own)
        )
    assert crossing == []
