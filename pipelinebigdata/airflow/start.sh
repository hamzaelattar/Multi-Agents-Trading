#!/usr/bin/env bash
set -euo pipefail

airflow_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export AIRFLOW_HOME="${XAUUSD_AIRFLOW_HOME:-$HOME/.local/share/xauusd-airflow}"
export AIRFLOW__CORE__DAGS_FOLDER="$airflow_dir/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__CORE__PARALLELISM=2
export MPLBACKEND=Agg

airflow_python="$AIRFLOW_HOME/venv/bin/python"
if [[ ! -x "$airflow_python" ]]; then
    python3 -m venv "$AIRFLOW_HOME/venv"
fi
if ! "$airflow_python" -c 'import airflow, airflow.providers.standard' 2>/dev/null; then
    airflow_version=3.4.0
    python_version="$("$airflow_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
    "$airflow_python" -m pip install "apache-airflow==$airflow_version" apache-airflow-providers-standard \
        --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-$airflow_version/constraints-$python_version.txt"
fi
export PATH="$AIRFLOW_HOME/venv/bin:$PATH"
exec "$AIRFLOW_HOME/venv/bin/airflow" standalone
