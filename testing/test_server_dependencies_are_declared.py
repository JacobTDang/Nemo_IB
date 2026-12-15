"""What the shipped servers import must be what the image installs.

The homelab image installs only the `server` dependency group, and the
Dockerfile's build-time check imports each server to prove it loads. A module
imported inside a function is invisible to both: the build passes, the image
ships, and the ImportError arrives on the first real call.

`get_congress_trades` was written that way -- `pdfplumber` imported inside
`fetch_house_ptr`, `bs4` inside `parse_senate_ptr` -- and neither was in the
server group. Nothing would have failed until someone asked the deployed
server about a House filing.
"""
import ast
import pathlib
import re
import sys
import tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent

# Modules the servers ship with, and the distribution that provides each.
# Anything imported but unmapped fails the test rather than passing quietly.
# The authoritative stdlib set, rather than a hand-kept list that drifts.
STDLIB = set(sys.stdlib_module_names)

MODULE_TO_DISTRIBUTION = {
    "aiohttp": "aiohttp", "bs4": "beautifulsoup4", "ddgs": "ddgs",
    "dotenv": "python-dotenv", "edgar": "edgartools", "httpx": "httpx",
    "lxml": "lxml", "mcp": "mcp", "numpy": "numpy", "pandas": "pandas",
    "pdfplumber": "pdfplumber", "requests": "requests",
    "trafilatura": "trafilatura", "yfinance": "yfinance",
    # Not named in the server group. They reach the image as requirements of
    # `mcp` (see its entry in uv.lock), so this adds no dependency.
    # tools/mcp_http.py already imports both, for every MCP server, and
    # news/api.py does the same for the news API.
    "starlette": "mcp", "uvicorn": "mcp",
}

# The packages the image copies in. Kept in step with the Dockerfile's COPY.
SHIPPED = ["tools/altdata_server", "tools/news_agregator",
           "tools/web_search_server", "tools/financial_modeling_engine",
           "news"]

# Our own top-level packages, which are not distributions and are not installed
# -- the image gets them by COPY, one line each, which is a separate way to be
# absent. `test_every_first_party_package_a_server_imports_is_copied_in` below
# is the check for that half; this set is only "not something pip installs".
FIRST_PARTY = {"tools", "agent", "state", "daemons", "data", "testing",
               "common", "research", "knowledge", "news"}


def _server_group() -> set:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return {dep.split("==")[0].strip().lower()
            for dep in data["dependency-groups"]["server"]}


def _imports(path: pathlib.Path) -> set:
    """Every top-level module name imported, at module scope or inside a def."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:      # a relative import is our own code
                continue
            if node.module:
                found.add(node.module.split(".")[0])
    return found


def _source_files():
    for package in SHIPPED:
        for path in (ROOT / package).rglob("*.py"):
            if "__pycache__" not in str(path):
                yield path


@pytest.mark.parametrize("path", sorted(_source_files(), key=str),
                         ids=lambda p: str(p.relative_to(ROOT)))
def test_every_import_is_installed_in_the_image(path):
    declared = _server_group()
    local = FIRST_PARTY

    for module in sorted(_imports(path)):
        if module in STDLIB or module in local:
            continue
        distribution = MODULE_TO_DISTRIBUTION.get(module)
        assert distribution is not None, (
            f"{path.relative_to(ROOT)} imports {module!r}, which this test "
            f"does not know how to map to a distribution. Add it to "
            f"MODULE_TO_DISTRIBUTION so the check can tell whether the image "
            f"installs it.")
        assert distribution.lower() in declared, (
            f"{path.relative_to(ROOT)} imports {module!r} but "
            f"{distribution!r} is not in the `server` dependency group, so it "
            f"is absent from the homelab image. A lazy import makes this fail "
            f"on the first call rather than at build time.")


# --- the other way a shipped import goes missing ----------------------------
#
# A distribution absent from the `server` group fails the build, because the
# Dockerfile imports every server. A *first-party* package absent from the COPY
# lines fails the same way -- but the Dockerfile is where both the copying and
# the check live, so this is worth stating separately: the README already
# records that `tools/mcp_http.py` was missed exactly this way on its first
# run, and `common/` is a new top-level package in the same position, imported
# by three of the five servers for `Secret` and by nothing that would notice it
# missing until import time.

def test_every_first_party_package_a_server_imports_is_copied_into_the_image():
    dockerfile = (ROOT / "Dockerfile").read_text()
    imported = {module for path in _source_files() for module in _imports(path)}
    needed = sorted((imported & FIRST_PARTY) - {"testing", "daemons"})
    assert needed, "no first-party imports found; the walk is measuring nothing"

    for package in needed:
        assert re.search(rf"^COPY .*\b{package}/", dockerfile, re.M), (
            f"the shipped servers import `{package}` and no COPY line in the "
            f"Dockerfile brings it in. It is absent at runtime, not at build "
            f"time -- the same way tools/mcp_http.py was.")


def test_the_runtime_stage_carries_everything_the_build_stage_copied():
    """Two-stage build: the runtime image copies named directories out of
    `base` rather than the whole tree, so a package added to one list and not
    the other builds clean and ships empty."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    into_base = set(re.findall(r"^COPY (?!--from)[^\n]*?\./(\w+)/\s*$",
                               dockerfile, re.M))
    into_runtime = set(re.findall(r"^COPY --from=base /app/(\w+) ",
                                  dockerfile, re.M))
    missing = sorted(into_base - into_runtime)
    assert not missing, (
        f"{missing} reach the build stage and not the runtime stage, so they "
        f"are absent from the image that actually runs")


# --- parsers pandas loads for us --------------------------------------------
#
# `pd.read_html` imports its parser itself: lxml for the default flavor, and
# bs4 plus html5lib for `flavor="bs4"`. Our code imports neither, so the import
# walk above cannot see them. The governance extractor falls back to the bs4
# flavor when lxml refuses a filing, and the image had no html5lib, so the
# fallback raised ImportError inside its own `except` (issue #112). lxml was
# present only because trafilatura depends on it -- one upgrade from gone.

READ_HTML_NEEDS = {
    None: {"lxml"},
    "lxml": {"lxml"},
    "bs4": {"beautifulsoup4", "html5lib"},
    "html5lib": {"beautifulsoup4", "html5lib"},
}


def _read_html_flavors(path: pathlib.Path) -> list:
    """The `flavor` of every `read_html(...)` call in a file; None if unset."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    flavors = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "read_html"):
            flavor = None
            for kw in node.keywords:
                if kw.arg == "flavor":
                    assert isinstance(kw.value, ast.Constant), (
                        f"{path.relative_to(ROOT)}: a computed read_html flavor "
                        f"cannot be checked; pass a literal")
                    flavor = kw.value.value
            flavors.append(flavor)
    return flavors


def test_every_parser_read_html_needs_is_installed_in_the_image():
    declared = _server_group()
    calls, missing = 0, []
    for path in _source_files():
        for flavor in _read_html_flavors(path):
            calls += 1
            for distribution in sorted(READ_HTML_NEEDS[flavor]):
                if distribution not in declared:
                    missing.append(f"{path.relative_to(ROOT)} read_html"
                                   f"(flavor={flavor!r}) needs {distribution}")

    assert calls, "no read_html call found; the check would pass vacuously"
    assert not missing, (
        "the `server` group lacks what pandas imports for these calls, so "
        "they fail in the image: " + "; ".join(sorted(set(missing))))
