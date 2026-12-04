"""Local MLflow runs and metrics shared by the training commands."""

from pathlib import Path

import mlflow


def run(directory, experiment, *, run_id=None):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    database = (directory / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{database}")
    if run_id is not None:
        return mlflow.start_run(run_id=run_id)
    existing = mlflow.get_experiment_by_name(experiment)
    experiment_id = (
        existing.experiment_id if existing is not None
        else mlflow.create_experiment(
            experiment, artifact_location=(directory / "mlflow_artifacts").as_uri()
        )
    )
    return mlflow.start_run(experiment_id=experiment_id)


def log_config(config):
    for section, values in config.items():
        params = {f"{section}.{name}": value for name, value in values.items()}
        mlflow.log_params(params)
    mlflow.log_dict(config, "config.json")


def log_metrics(prefix, metrics, step):
    mlflow.log_metrics({f"{prefix}/{key}": float(value) for key, value in metrics.items()}, step=step)


def log_artifact(path, artifact_path):
    mlflow.log_artifact(str(path), artifact_path=artifact_path)
