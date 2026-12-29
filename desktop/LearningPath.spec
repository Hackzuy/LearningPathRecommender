from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
datas = [(str(root / ".env.example"), ".")]
datas += [(str(root / "interface" / "streamlit_frontend.py"), "interface")]
datas += [(str(root / "tools" / "smoke_test.py"), "tools")]
script_dir = root / "scripts" / "08_recommendation_scripts"
for name in ["recommend_next_concepts_full_graph.py", "recommend_next_concepts_full_graph_base.py", "build_branched_learning_paths_local.py"]:
    datas.append((str(script_dir / name), "scripts/08_recommendation_scripts"))
data_root = root / "data" / "processed" / "06_LLM_output"
required = [
    data_root / "11_graph_features" / "concept_graph_features.csv",
    data_root / "12_next_concept_training_data" / "next_concept_feature_columns.json",
    data_root / "13_lightgbm_ranker" / "lightgbm_next_concept_ranker.joblib",
]
required += list((data_root / "09_leaf_topic_graphs").glob("*/concept_edges_all.csv"))
required += list((data_root / "18_api_outputs" / "concept_whitelists").glob("*.csv"))
for path in required:
    if not path.is_file():
        raise FileNotFoundError(path)
    datas.append((str(path), str(path.parent.relative_to(root))))
for package in ["streamlit", "webview", "lightgbm"]:
    datas += collect_data_files(package)
for package in ["streamlit", "requests", "httpx", "scikit-learn", "lightgbm"]:
    datas += copy_metadata(package)
hiddenimports = ["api.learning_path_api", "pandas", "networkx", "joblib", "lightgbm", "sklearn", "httpx", "fastapi.testclient"]
for package in ["streamlit", "uvicorn", "sklearn"]:
    hiddenimports += collect_submodules(package, filter=lambda name: ".tests" not in name)
a = Analysis(
    [str(root / "tools" / "desktop_app.py")], pathex=[str(root)],
    binaries=[], datas=datas, hiddenimports=hiddenimports,
    excludes=["IPython", "jupyterlab", "notebook", "pytest", "tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="LearningPath", console=False, upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name="LearningPath", upx=False)
