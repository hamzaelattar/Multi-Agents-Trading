"""Keep JForex evidence and HistData candidates separate from the originals."""

import hashlib
import csv
from datetime import datetime
from decimal import Decimal
import io
import json
from pathlib import Path
import shutil
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipelinebigdata.shared.layout import JFOREX_SESSIONS, Layout


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_exact(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    original = digest(source)
    if not target.exists():
        with source.open('rb') as src, target.open('xb') as dest:
            shutil.copyfileobj(src, dest, 1024 * 1024)
    if digest(target) != original:
        raise ValueError(f'Fichier cible différent : {target}')


def stage(root):
    layout = Layout(root, root / 'data', 'full_notebooks')
    for session, days in JFOREX_SESSIONS.items():
        source = f'source_runs/{session}'
        journal = layout.input(f'{source}/heures.tsv')
        if not journal.is_file():
            continue
        if session.startswith('jforex_borne') and not layout.input(f'{source}/2026-11-23.csv').is_file():
            continue
        copy_exact(journal, layout.canonical_input(f'{source}/heures.tsv'))
        for day in days:
            identity = f'{source}/{day}.audit.json'
            audit = layout.input(identity)
            if not audit.is_file():
                continue
            data_file = layout.input(f'{source}/{day}.csv')
            detail = json.loads(audit.read_text(encoding='utf-8'))
            if not data_file.is_file() or digest(data_file) != detail['sha256']:
                raise ValueError(f'Empreinte JForex invalide : {day}')
            copy_exact(audit, layout.canonical_input(identity))
            if detail['status'] == 'audited':
                copy_exact(data_file, layout.canonical_input(f'{source}/{day}.csv'))
    followup = 'source_runs/verifications_jforex_2026-11-24'
    for name in ('preuves_decimales_2021-01-05.json', 'comparaisons_verification.json'):
        copy_exact(layout.input(f'{followup}/{name}'), layout.canonical_input(f'reports/{name}'))
    evidence = layout.input('reports/preuves_decimales_2021-01-05.json')
    proof = json.loads(evidence.read_text(encoding='utf-8'))
    repairs = [r for r in proof['repair_evidence'] if r['status'] == 'exact_unique']
    if len(repairs) != 121 or not all(r['exact_splits'] == 1 for r in repairs):
        raise ValueError('Les preuves ne confirment pas les 121 reconstructions attendues.')
    payload = io.StringIO(newline='')
    writer = csv.writer(payload)
    writer.writerow(['timestamp_utc', 'ask', 'bid', 'ask_volume', 'bid_volume'])
    for row in repairs:
        t = datetime.fromisoformat(row['timestamp_utc']).isoformat(timespec='milliseconds').replace('+00:00', 'Z')
        writer.writerow([t, *(format(Decimal(v), 'f') for v in row['reference_values'])])
    normalized = payload.getvalue().encode('utf-8')
    patch = layout.canonical_input('recovered/dukascopy/2021/01/XAUUSD_2021-01-05_reconstruction_decimales_unique.csv')
    patch.parent.mkdir(parents=True, exist_ok=True)
    if not patch.exists():
        with patch.open('xb') as file:
            file.write(normalized)
    if patch.read_bytes() != normalized:
        raise ValueError('Le lot de reconstructions existant diffère de ses preuves.')
    manifest = layout.canonical_input('manifests/JForex_2021-01-05_reconstruction.audit.json')
    if not manifest.exists():
        with manifest.open('x', encoding='utf-8') as file:
            json.dump({'status': 'compared_pending_validation', 'ticks': len(repairs),
                       'sha256': digest(patch), 'source_reference_sha256': proof['jforex_sha256'],
                       'evidence_sha256': digest(evidence), 'add_to_tick_count': False}, file, indent=2)
            file.write('\n')
    hist = layout.input('recovered/autres_fournisseurs/histdata/2025/08')
    nominal = hist / 'XAUUSD_2025-08-05_HistData_UTC.csv'
    if nominal.is_file():
        target = layout.canonical_input('quarantine/XAUUSD_2025-08-05_HistData_UTC_plus5_non_valide.csv')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(target)
        nominal.rename(target)
    print('Bronze lots staged individually, original CSVs untouched.')


if __name__ == '__main__':
    stage(Path(sys.argv[1]).resolve(strict=True))
