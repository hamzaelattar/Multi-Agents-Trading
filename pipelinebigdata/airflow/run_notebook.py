"""Execute a notebook from disk and forward its progress to Airflow."""

import argparse
import os
from datetime import date, datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import nbformat
from nbclient import NotebookClient


class LoggingNotebookClient(NotebookClient):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cell_timings = []

    async def async_execute_cell(self, cell, cell_index, *args, **kwargs):
        if cell.cell_type != "code" or not cell.source.strip():
            return await super().async_execute_cell(cell, cell_index, *args, **kwargs)

        identifier = cell.get("id", str(cell_index + 1))
        started = datetime.now(timezone.utc)
        timer = perf_counter()
        state = "interrompue"
        print(f"[{started.isoformat()}] Début cellule {identifier}", flush=True)
        try:
            result = await super().async_execute_cell(cell, cell_index, *args, **kwargs)
            state = "terminée"
            return result
        except Exception:
            state = "erreur"
            raise
        finally:
            ended = datetime.now(timezone.utc)
            seconds = perf_counter() - timer
            self.cell_timings.append((identifier, started, ended, seconds, state))
            print(f"[{ended.isoformat()}] Fin cellule {identifier} · {seconds:.3f} s · {state}", flush=True)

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
    # A resumed or failed execution must never show stale outputs on unvisited cells.
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)

    log_root = path.parent / "outputs" / "journaux"
    log_root.mkdir(parents=True, exist_ok=True)
    archive = Path(mkdtemp(prefix="execution-", dir=log_root)) / path.name
    print(f"{path.name} · {mode} · {os.environ['XAUUSD_RUN_LABEL']}", flush=True)
    client = LoggingNotebookClient(
        notebook,
        kernel_name="xauusd-spark",
        timeout=None,
        resources={"metadata": {"path": str(path.parent)}},
    )
    started = datetime.now(timezone.utc)
    timer = perf_counter()
    state = "interrompu"
    try:
        client.execute()
        state = "terminé"
    except Exception:
        state = "en erreur"
        raise
    finally:
        ended = datetime.now(timezone.utc)
        seconds = perf_counter() - timer
        lines = [
            "## Journal de cette exécution Airflow",
            "",
            f"- Mode : `{mode}` · run : `{os.environ['XAUUSD_RUN_LABEL']}`.",
            f"- Début UTC : `{started.isoformat()}`.",
            f"- Fin UTC : `{ended.isoformat()}`.",
            f"- Durée murale : **{seconds:.3f} s** · état : **{state}**.",
            "",
            "Les sorties stdout, stderr et les affichages sont sous les cellules exécutées.",
            "",
            "| Cellule | Début UTC | Fin UTC | Durée (s) | État |",
            "| --- | --- | --- | ---: | --- |",
        ]
        for identifier, first, last, elapsed, outcome in client.cell_timings:
            lines.append(
                f"| `{identifier}` | {first.isoformat()} | {last.isoformat()} | {elapsed:.3f} | {outcome} |"
            )
        notebook.cells.insert(1, nbformat.v4.new_markdown_cell("\n".join(lines)))
        try:
            nbformat.write(notebook, archive)
        except OSError:
            if state == "terminé":
                raise
            print(f"Impossible d’enregistrer le journal dans {archive}.", flush=True)
        else:
            print(f"Journal notebook : {archive} · {seconds:.3f} s · {state}", flush=True)
    print(f"{path.name} terminé.", flush=True)


if __name__ == "__main__":
    main()
