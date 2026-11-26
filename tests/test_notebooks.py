import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def read_cells(path):
    return json.loads(path.read_text(encoding="utf-8"))["cells"]


def run_cells(path):
    namespace = {}
    for cell in read_cells(path):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture
def project(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / "notebooks").mkdir(parents=True)
    shutil.copytree(ROOT / "src", project / "src", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.syspath_prepend(str(project))
    return project


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.stem)
def test_notebook_cells_have_unique_ids_and_line_based_source(path):
    cells = read_cells(path)
    ids = [cell["id"] for cell in cells]
    assert all(ids) and len(ids) == len(set(ids))
    for cell in cells:
        parts = cell["source"]
        if isinstance(parts, list):
            assert parts == "".join(parts).splitlines(keepends=True)


@pytest.mark.parametrize("start", ["workspace", ".", "notebooks"])
def test_run_all_without_generated_artifacts(tmp_path, project, monkeypatch, start):
    if start == "workspace":
        nested = tmp_path / "BaiTap" / "Chuong03_DataScienceVaMachineLearningCoBan" / "00_ProjectModule3"
        nested.parent.mkdir(parents=True)
        project = project.rename(nested)
    monkeypatch.chdir(tmp_path if start == "workspace" else project / start)
    for path in NOTEBOOKS:
        namespace = run_cells(path)
        assert namespace["PROJECT_ROOT"] == project


def test_eda_and_preprocessing_use_same_training_groups(project, monkeypatch):
    data = project / "data" / "processed"
    data.mkdir(parents=True)
    pd.DataFrame({
        "group_id": list("aabbccddee"),
        "price_vnd": list(range(100, 110)),
    }).to_csv(data / "cars_merged.csv", index=False)
    monkeypatch.chdir(project / "notebooks")
    eda = run_cells(NOTEBOOKS[0])
    prep = run_cells(NOTEBOOKS[1])
    assert set(eda["train_df"].group_id) == set(prep["train_df"].group_id)
    assert set(prep["train_df"].group_id).isdisjoint(prep["test_df"].group_id)


def test_explainability_loads_saved_model(project, monkeypatch):
    directory = project / "backend" / "model"
    directory.mkdir(parents=True)
    joblib.dump(DummyRegressor().fit([[1]], [123.0]), directory / "best_model.joblib")
    monkeypatch.chdir(project)
    model = run_cells(NOTEBOOKS[-1])["model"]
    assert model.predict([[0]]).item() == 123.0
