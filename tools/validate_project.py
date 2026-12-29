"""Validate project setup without network calls or changes to datasets."""

from __future__ import annotations

import ast
import importlib.metadata
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMPORT_DISTRIBUTIONS = {
    "bs4": "beautifulsoup4",
    "dotenv": "python-dotenv",
    "sklearn": "scikit-learn",
    "tavily": "tavily-python",
    "IPython": "ipython",
    "webview": "pywebview",
}


def main() -> int:
    errors = []
    imports = set()
    environment_keys = set()
    sources = list(ROOT.glob("api/*.py")) + list(ROOT.glob("interface/*.py"))
    sources += list(ROOT.glob("scripts/**/*.py")) + list(ROOT.glob("tools/*.py"))
    source_texts = [(str(path.relative_to(ROOT)), path.read_text(encoding="utf-8-sig")) for path in sources]
    for path in ROOT.glob("notebooks/*.ipynb"):
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for index, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source_texts.append((f"{path.name}:cell {index}", "".join(cell["source"])))
    for label, source in source_texts:
        try:
            tree = ast.parse(source, filename=label)
        except SyntaxError as exc:
            errors.append(f"Syntax: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(item.name.split(".")[0] for item in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split(".")[0])
            elif isinstance(node, ast.Call) and node.args:
                name = ast.unparse(node.func)
                if name in {"os.getenv", "os.environ.get"} and isinstance(node.args[0], ast.Constant):
                    environment_keys.add(node.args[0].value)
    requirements = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name = re.split(r"[\[<>=!~; ]", line.strip())[0].lower().replace("_", "-")
            if name in requirements:
                errors.append(f"Duplicate requirement: {name}")
            requirements[name] = line
    for module in sorted(imports - sys.stdlib_module_names - {"api"}):
        distribution = IMPORT_DISTRIBUTIONS.get(module, module).lower().replace("_", "-")
        if distribution not in requirements:
            errors.append(f"Missing dependency declaration: {module} ({distribution})")
    template_keys = {
        line.split("=", 1)[0].strip()
        for line in (ROOT / ".env.example").read_text().splitlines()
        if "=" in line and not line.startswith("#")
    }
    for key in sorted(environment_keys - template_keys):
        errors.append(f"Missing environment template setting: {key}")
    for name, requirement in requirements.items():
        try:
            version = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"Dependency not installed: {name}")
            continue
        try:
            from packaging.requirements import Requirement

            if not Requirement(requirement).specifier.contains(version):
                errors.append(f"Installed {name} {version} does not satisfy {requirement}")
        except ImportError:
            errors.append("Install packaging to validate dependency versions")
            break
    assets = [
        "11_graph_features/concept_graph_features.csv",
        "12_next_concept_training_data/next_concept_feature_columns.json",
        "13_lightgbm_ranker/lightgbm_next_concept_ranker.joblib",
        "09_leaf_topic_graphs",
        "18_api_outputs/concept_whitelists/allowed_concepts_all_topics.csv",
    ]
    for asset in assets:
        if not (ROOT / "data/processed/06_LLM_output" / asset).exists():
            errors.append(f"Missing application asset: {asset}")
    print(f"Checked {len(sources)} Python files and {len(source_texts) - len(sources)} notebook cells.")
    print(f"Checked {len(requirements)} dependencies and {len(environment_keys)} environment settings.")
    if errors:
        for error in errors:
            print(f"FAIL: {error}")
        return 1
    print("Project validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
