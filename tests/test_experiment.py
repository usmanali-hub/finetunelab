import json

from finetunelab.cli import main
from finetunelab.experiment import run_experiment


def test_experiment_smoke_writes_artifacts(tmp_path):
    results = run_experiment(seed=42, n=600, rank=4, out_dir=tmp_path)
    for name in ("results.json", "RESULTS.md", "curves.csv", "curves.png",
                 "error_analysis.md"):
        assert (tmp_path / name).exists(), name
        assert (tmp_path / name).stat().st_size > 0, name

    on_disk = json.loads((tmp_path / "results.json").read_text())
    assert on_disk["dataset"]["n_total"] == 600
    assert set(on_disk["models"]) == {
        "majority", "sklearn_logreg", "numpy_full", "numpy_lora"
    }
    # Trained models must beat the majority baseline on this task.
    maj = on_disk["models"]["majority"]["accuracy"]
    for name in ("sklearn_logreg", "numpy_full", "numpy_lora"):
        assert on_disk["models"][name]["accuracy"] > maj
    # Adapter trains strictly fewer parameters than the full model.
    assert (on_disk["models"]["numpy_lora"]["trainable_params"]
            < on_disk["models"]["numpy_full"]["trainable_params"])
    # Error analysis accounts for every error.
    ea = on_disk["error_analysis"]
    assert ea["n_errors"] == len(ea["errors"])
    assert sum(d["errors"] for d in ea["by_kind"].values()) == ea["n_errors"]

    curves = (tmp_path / "curves.csv").read_text().splitlines()
    assert curves[0].startswith("model,epoch,lr,train_loss")
    assert any(line.startswith("numpy_full,") for line in curves)
    assert any(line.startswith("numpy_lora,") for line in curves)


def test_experiment_is_deterministic(tmp_path):
    a = run_experiment(seed=42, n=600, rank=4, out_dir=tmp_path / "a")
    b = run_experiment(seed=42, n=600, rank=4, out_dir=tmp_path / "b")
    for name in a["models"]:
        assert a["models"][name]["accuracy"] == b["models"][name]["accuracy"]
        assert a["models"][name]["macro_f1"] == b["models"][name]["macro_f1"]


def test_cli_predict_smoke(capsys):
    rc = main(["predict", "my parcel never arrived and tracking is stuck"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "delivery" in out
