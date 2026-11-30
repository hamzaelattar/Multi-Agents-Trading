"""Physical paths for XAUUSD sources and stage outputs."""

from pathlib import Path, PurePosixPath


STAGES = {"bronze": "bronze", "silver": "silver", "gold": "gold", "dataset": "dataset_builder"}
PROVIDERS = {
    "histdata": "histdata",
    "touhid_xauusd": "touhid",
    "carlos_silva_xauusd": "carlos_silva",
}
JFOREX_SESSIONS = {
    "jforex_borne_2026-11-23": ("2026-11-23",),
    "verifications_jforex_2026-11-24": ("2007-03-20", "2007-04-10", "2021-01-05", "2022-07-05", "2025-08-05"),
}


def manifest_stage(name):
    if name.startswith(("dataset", "tests_dataset")):
        return "dataset"
    if name.startswith(("gold", "tests_gold")) or name in {"causality", "catalogue_features"}:
        return "gold"
    if name.startswith(("normalized", "silver", "bars", "tests_silver")) or name in {"legacy_identity", "validation"}:
        return "silver"
    if name.startswith("bronze") or name in {"archive_integrity", "tests_bronze"}:
        return "bronze"
    raise ValueError(f"Manifeste sans étape propriétaire : {name}")


class Layout:
    def __init__(self, project, data, run):
        self.project = Path(project)
        self.data = Path(data)
        self.run = run
        self.pipeline = self.project / "pipelinebigdata"
        self.acquisition = self.pipeline / "bronze" / "outputs" / "acquisition"
        self.legacy_run = self.data / "pipeline_runs" / run
        self.legacy = self.legacy_run.is_dir() and not (
            self.stage_root("bronze") / "reports" / "catalogue_bronze.json"
        ).is_file()

    def stage_root(self, stage):
        return self.pipeline / STAGES[stage] / "outputs" / self.run

    def report_dir(self, stage):
        if self.legacy:
            return self.legacy_run / "reports/spark_xauusd"
        return self.stage_root(stage) / "reports"

    def manifest_dir(self, stage):
        if self.legacy:
            return self.legacy_run / "manifests/spark_xauusd"
        return self.stage_root(stage) / "manifests"

    def artifact(self, stage, name, legacy):
        if self.legacy:
            return self.legacy_run / legacy
        return self.stage_root(stage) / name

    def canonical_input(self, identity):
        path = PurePosixPath(identity)
        parts = path.parts
        if len(parts) == 3 and parts[0] == "source_runs" and parts[1] in JFOREX_SESSIONS:
            session = parts[1]
            for day in JFOREX_SESSIONS[session]:
                if path.name == f"{day}.audit.json":
                    return self.acquisition / "manifests" / f"JForex_{day}.audit.json"
                if path.name == f"{day}.csv" and day != "2021-01-05":
                    return self.data / "xauusd/jforex" / day[:4] / day[5:7] / f"XAUUSD_{day}_JForex_UTC.csv"
            if path.name == "heures.tsv":
                suffix = "borne" if session.startswith("jforex_borne") else "verifications"
                return self.acquisition / "logs" / f"JForex_{suffix}_2026-11-24.tsv"
            if path.name in {"comparaisons_verification.json", "preuves_decimales_2021-01-05.json"}:
                return self.acquisition / "reports" / path.name
        if len(parts) == 1 and path.name.startswith("XAUUSD_Ticks_") and path.suffix == ".csv":
            return self.data / "xauusd/historical" / path.name
        if parts[:2] == ("recovered", "dukascopy") and path.name.endswith("_JForex_UTC.csv"):
            return self.data / "xauusd/jforex" / Path(*parts[2:])
        if parts[:2] == ("recovered", "autres_fournisseurs"):
            provider = parts[2]
            remainder = parts[3:]
            raw = (
                provider == "histdata" and len(remainder) > 3 and remainder[2] == "brut" and path.suffix == ".csv"
                or provider == "touhid_xauusd" and len(remainder) > 2 and remainder[1] == "brut" and path.suffix == ".gz"
                or provider == "carlos_silva_xauusd" and path.suffix == ".parquet"
            )
            if raw:
                return self.data / "xauusd" / PROVIDERS[provider] / Path(*remainder)
        return self.acquisition / Path(*parts)

    def input(self, identity):
        canonical = self.canonical_input(identity)
        return canonical if canonical.exists() else self.data / identity

    def source_ids(self, pattern):
        results = {p.relative_to(self.data).as_posix() for p in self.data.glob(pattern) if p.is_file()}
        results.update(
            p.relative_to(self.acquisition).as_posix() for p in self.acquisition.glob(pattern) if p.is_file()
        )
        prefix = "recovered/dukascopy/"
        if pattern.startswith(prefix):
            base = self.data / "xauusd/jforex"
            results.update(
                prefix + p.relative_to(base).as_posix()
                for p in base.glob(pattern.removeprefix(prefix)) if p.is_file()
            )
        return sorted(results)
