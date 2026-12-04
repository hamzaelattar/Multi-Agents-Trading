"""Atomic publication of resumable local training checkpoints."""

import gzip
import io
import json
import os
import random
import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from stable_baselines3 import SAC


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("La reprise exige le même nombre de GPU CUDA.")
        torch.cuda.set_rng_state_all(state["cuda"])


@contextmanager
def writer_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if not lock.tell():
            lock.write(b"\0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Un autre processus écrit dans {directory}.") from exc
        yield  # Closing the handle releases the OS lock, including after a crash.


def sync_directory(path):
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def sync_file(path):
    with path.open("r+b") as file:
        os.fsync(file.fileno())


@contextmanager
def atomic_file(path, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        options = {} if "b" in mode else {"encoding": "utf-8"}
        with temporary.open(mode, **options) as file:
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def save_torch(payload, path):
    with atomic_file(path, "wb") as file:
        torch.save(payload, file)


class JointCheckpoints:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.index = self.directory / "checkpoints.json"

    def _references(self):
        if self.index.exists():
            return json.loads(self.index.read_text(encoding="utf-8"))
        return {}

    def _path(self, name):
        if len(name) != 37 or not name.startswith("step-") or any(
            character not in "0123456789abcdef" for character in name[5:]
        ):
            raise ValueError("Identifiant de checkpoint invalide.")
        path = (self.directory / name).resolve()
        if path.parent != self.directory or path.name != name:
            raise ValueError("Le checkpoint doit rester dans son dossier.")
        return path

    def find(self, tag):
        try:
            name = self._references()[tag]
        except KeyError as exc:
            raise FileNotFoundError(f"Checkpoint {tag} absent dans {self.directory}.") from exc
        return self._path(name)

    def save(self, qr, sac, state, *, tags):
        references = self._references()
        old_names = set(references.values())
        name = f"step-{uuid4().hex}"
        destination = self._path(name)
        staging = self.directory / f".{name}.tmp"
        staging.mkdir()
        try:
            qr.save(staging / "qrdqn.zip")
            sac.save(staging / "sac.zip")
            for agent, label in ((qr, "qrdqn"), (sac, "sac")):
                with gzip.open(staging / f"{label}.pkl.gz", "wb", compresslevel=1) as compressed:
                    with io.BufferedWriter(compressed) as file:
                        agent.save_replay_buffer(file)
            torch.save(state, staging / "state.pt")
            for path in staging.iterdir():
                sync_file(path)
            sync_directory(staging)
            staging.rename(destination)
        finally:
            if staging.is_dir() and staging.resolve().parent == self.directory:
                shutil.rmtree(staging, ignore_errors=True)
        references.update(dict.fromkeys(tags, name))
        with atomic_file(self.index, "w") as file:
            json.dump(references, file, indent=2)
        for obsolete in old_names - set(references.values()):
            shutil.rmtree(self._path(obsolete), ignore_errors=True)

    def load(self, tag, qr_class, device, *, with_replay):
        path = self.find(tag)
        # These files contain Python objects and must come from this local run.
        state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
        qr = qr_class.load(path / "qrdqn.zip", device=device)
        sac = SAC.load(path / "sac.zip", device=device)
        if with_replay:
            for agent, name in ((qr, "qrdqn"), (sac, "sac")):
                with gzip.open(path / f"{name}.pkl.gz", "rb") as compressed:
                    with io.BufferedReader(compressed) as file:
                        agent.load_replay_buffer(file)
        return qr, sac, state
