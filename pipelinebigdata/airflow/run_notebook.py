"""Execute a notebook from disk and forward its progress to Airflow."""

import argparse
import os
from datetime import date
from pathlib import Path

import nbformat
from nbclient import NotebookClient


class LoggingNotebookClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        elif msg["msg_type"] in {"display_data", "execute_result"}:
            markdown = msg["content"]["data"].get("text/markdown")
            if markdown:
                print(markdown, flush=True)
        return super().process_message(msg, cell, cell_index)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("notebook", type=Path)
    args = parser.parse_args()
    root = Path(os.environ["XAUUSD_PROJECT_DIR"])
    path = root / "pipelinebigdata" / args.notebook
    mode = os.environ["XAUUSD_MODE"]
    if mode == "PILOT":
        try:
            start = date.fromisoformat(os.environ.get("XAUUSD_FROM", ""))
            end = date.fromisoformat(os.environ.get("XAUUSD_TO", ""))
        except ValueError as exc:
            parser.error(f"Le mode PILOT exige deux dates AAAA-MM-JJ ({exc}).")
        if start >= end:
            parser.error("La date de fin doit suivre la date de début.")

    notebook = nbformat.read(path, as_version=4)
    print(f"{path.name} · {mode} · {os.environ['XAUUSD_RUN_LABEL']}", flush=True)
    client = LoggingNotebookClient(
        notebook,
        kernel_name="xauusd-spark",
        timeout=None,
        resources={"metadata": {"path": str(path.parent)}},
    )
    client.execute()
    print(f"{path.name} terminé.", flush=True)


if __name__ == "__main__":
    main()
