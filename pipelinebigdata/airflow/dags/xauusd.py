"""Orchestrate the existing XAUUSD notebook pipeline."""

from datetime import timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.sdk import DAG, Param


PROJECT = Path(__file__).resolve().parents[3]
STAGES = {
    "bronze": "bronze/01_Bronze.ipynb",
    "silver": "silver/02_Silver.ipynb",
    "gold": "gold/03_Gold.ipynb",
    "dataset_builder": "dataset_builder/04_Dataset_Builder.ipynb",
}

with DAG(
    dag_id="xauusd_pipeline",
    description="Pipeline XAUUSD · Bronze, Silver, Gold et Dataset Builder",
    schedule=None,
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=2)},
    params={
        "mode": Param("FULL", enum=["FULL", "TEST", "PILOT"]),
        "label": Param("notebooks", type="string", pattern="^[A-Za-z0-9_-]*$"),
        "from_date": Param(None, type=["null", "string"], description="PILOT uniquement · AAAA-MM-JJ"),
        "to_date": Param(None, type=["null", "string"], description="PILOT uniquement · borne finale UTC exclue"),
        "dataset_options": Param({}, type="object", description="Options du Dataset Builder"),
    },
    tags=["xauusd", "spark"],
) as dag:
    previous = None
    for stage, notebook in STAGES.items():
        current = BashOperator(
            task_id=stage,
            bash_command=(
                'exec "${XAUUSD_SPARK_PYTHON:-$HOME/.local/share/xauusd-spark/bin/python}" '
                '"$XAUUSD_PROJECT_DIR/pipelinebigdata/airflow/run_notebook.py" "$XAUUSD_NOTEBOOK"'
            ),
            env={
                "XAUUSD_PROJECT_DIR": str(PROJECT),
                "XAUUSD_NOTEBOOK": notebook,
                "XAUUSD_MODE": "{{ params.mode }}",
                "XAUUSD_RUN_LABEL": "{{ params.label }}",
                "XAUUSD_FROM": "{{ params.from_date or '' }}",
                "XAUUSD_TO": "{{ params.to_date or '' }}",
                "XAUUSD_DATASET_OPTIONS": "{{ params.dataset_options | tojson }}",
                "XAUUSD_STEPS": "02,03,04,05,06,07,08,09,10,11,12,13,14,15,16,17,18,19,20",
                "PYTHONUNBUFFERED": "1",
                "MPLBACKEND": "Agg",
                **({"XAUUSD_SPARK_THREADS": "4", "XAUUSD_SPARK_SHUFFLE_PARTITIONS": "512"}
                   if stage == "silver" else {}),
            },
            append_env=True,
            do_xcom_push=False,
        )
        if previous is not None:
            previous >> current
        previous = current
