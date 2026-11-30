"""Shared Spark setup, checkpoint handling and plotting for the XAUUSD notebooks."""

from collections import Counter, defaultdict, deque
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import csv, gzip, json, math, os, platform, re, shutil, subprocess, sys
from IPython.display import Markdown, display

from matplotlib import dates as mdates
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

from .layout import Layout, manifest_stage

def locate_project():
    candidates = [Path.cwd(), *Path.cwd().parents, Path.home() / 'OneDrive/Desktop/Multi-Agents-Trading',
                  *sorted(Path('/mnt/c/Users').glob('*/OneDrive/Desktop/Multi-Agents-Trading'))]
    return next((p for p in candidates if (p / 'data').is_dir() and (p / 'pipelinebigdata').is_dir()), Path.cwd())


def initialize(STAGE):
    SMA = EMA = [5, 10, 20, 50]
    CFG = dict(
        mode=os.getenv('XAUUSD_MODE', 'FULL').upper(),
        resume_mode=os.getenv('XAUUSD_RESUME_MODE', 'FULL').upper(),
        root=Path(os.getenv('XAUUSD_PROJECT_DIR', str(locate_project()))).resolve(),
        start=os.getenv('XAUUSD_FROM'), end=os.getenv('XAUUSD_TO'),
        scratch=Path(os.getenv('XAUUSD_SPARK_TMP', str(Path.home() / '.cache/xauusd-spark'))).resolve(),
        steps=set(os.getenv('XAUUSD_STEPS', '02,03,04,05,06,07,08,09,10,11,12,13,14,15,16,17,18,19,20').split(',')),
        source_ids=['historical_old', 'historical_recent', 'touhid', 'carlos', 'jforex'],
        timeframes=['M1','M5','M15','M30','H1','H4','D1','W1','MN1'],
        main='M5', higher=['M15','H1','H4','D1'],
        sma=SMA, ema=EMA, rsi=[7,14], macd=[(5,13,4),(5,26,4)], stoch=[(9,3),(14,3)],
        cci=[14], atr=[7,14], bollinger=[(20,2)], obv=[10,20],
        extra={'price','trend','momentum','volatility','statistics','microstructure','time'},
        extra_window=20, roc=10, adx=14, sar_step=.02, sar_max=.2,
        max_gap_seconds=180, volume_required=False, allowed_quality=['OK'], instrument='XAUUSD',
        dataset_sources=['historical_old','historical_recent','touhid','carlos','jforex','fixture'],
        dataset_start=None, dataset_end=None, features=['sma_5','rsi_7','tick_obv_delta_10'],
        split=None, scaler='standard', lookback=1, benchmark_full=os.getenv('XAUUSD_BENCHMARK_FULL','0')=='1',
        benchmark_levels=os.getenv('XAUUSD_BENCHMARK_LEVELS','day').split(','),
        # Ajouter des périodes HistData uniquement après rapprochement prix/horloge documenté.
        histdata_windows=[('2021-01-05','2021-01-06',5),('2025-08-05','2025-08-06',4)],
        # Ces deux fenêtres HistData servent à la comparaison, leur admission se règle via source_ids.
    )
    data = Path(os.getenv('XAUUSD_DATA_DIR', str(CFG['root'] / 'data'))).resolve()
    started_at = perf_counter()
    mode = CFG['mode']
    run_mode = CFG['resume_mode'] if mode in {'RESUME','SNAPSHOT'} else mode
    assert run_mode in {'TEST','PILOT','FULL'} and mode in {'TEST','PILOT','FULL','RESUME','SNAPSHOT'}
    if run_mode == 'FULL':
        start, end = date(2004,1,1), date(2026,11,24)
    elif run_mode == 'TEST':
        start, end = date(2025,8,5), date(2025,8,6)
    else:
        if not CFG['start'] or not CFG['end']:
            raise ValueError('Le mode PILOT demande XAUUSD_FROM et XAUUSD_TO (borne UTC exclue).')
        start, end = map(date.fromisoformat, (CFG['start'], CFG['end']))
    assert start < end
    if CFG['instrument']!='XAUUSD':
        raise ValueError('Le catalogue installé couvre XAUUSD.')
    run_folder = {'FULL': 'full', 'TEST': 'test', 'PILOT': f'pilot_{start}_{end}'}[run_mode]
    label = os.getenv('XAUUSD_RUN_LABEL', 'notebooks' if run_mode == 'FULL' else '')
    if label and not re.fullmatch(r'[A-Za-z0-9_-]+', label):
        raise ValueError('XAUUSD_RUN_LABEL doit contenir des lettres, chiffres, tirets ou underscores.')
    run_id = f'{run_folder}_{label}' if label else run_folder
    layout = Layout(CFG['root'], data, run_id)
    reports = layout.report_dir(STAGE)
    def source_path(identity):
        return layout.input(identity)
    assert 'onedrive' not in str(CFG['scratch']).lower() and not CFG['scratch'].is_relative_to(data)

    def say(text):
        display(Markdown(text))

    def active(step):
        return mode != 'SNAPSHOT' and step in CFG['steps']

    def probe(command):
        try:
            result = subprocess.run(command, text=True, encoding='utf8', errors='replace', capture_output=True, timeout=7)
            return ((result.stdout or result.stderr).replace('\x00','').strip().splitlines() or [''])[0] if result.returncode == 0 else 'indisponible'
        except (OSError, subprocess.TimeoutExpired):
            return 'indisponible'

    psutil = __import__('psutil') if find_spec('psutil') else None
    ram = psutil.virtual_memory() if psutil else None
    cores = len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else os.cpu_count() or 2
    avail = ram.available / 2**30 if ram else 4
    workers = min(cores, max(2, int(avail // 1.5)), 6)
    if os.getenv('XAUUSD_SPARK_THREADS'):
        workers = min(cores, max(1, int(os.environ['XAUUSD_SPARK_THREADS'])))
    driver_gib = max(1, min(6, int(avail * .55)))
    shuffle_partitions = max(128,workers*32) if run_mode=='FULL' else max(8,workers*4)
    shuffle_override = os.getenv('XAUUSD_SPARK_SHUFFLE_PARTITIONS')
    if shuffle_override:
        shuffle_partitions = max(shuffle_partitions, int(shuffle_override))
    cpu_name = os.environ.get('PROCESSOR_IDENTIFIER') or platform.processor() or platform.machine()
    if Path('/proc/cpuinfo').is_file():
        cpu_name = next((line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                         if line.startswith('model name')),cpu_name)
    spark_options = {'spark.driver.memory': f'{driver_gib}g', 'spark.sql.shuffle.partitions': str(shuffle_partitions),
                     'spark.sql.adaptive.enabled':'true', 'spark.sql.parquet.enableVectorizedReader':'true','spark.sql.files.maxPartitionBytes':str(96*2**20),
                     'spark.local.dir':str(CFG['scratch']), 'spark.sql.session.timeZone':'UTC',
                     'spark.driver.bindAddress':'127.0.0.1','spark.driver.host':'127.0.0.1',
                     'spark.sql.parquet.compression.codec':'zstd',
                     'spark.sql.parquet.outputTimestampType':'TIMESTAMP_MICROS',
                     'spark.sql.execution.arrow.pyspark.enabled':'false'}
    if shuffle_override:
        # Keep the requested smaller shuffle partitions instead of merging them again.
        spark_options['spark.sql.adaptive.coalescePartitions.enabled'] = 'false'
    free_data = shutil.disk_usage(data if data.exists() else Path.cwd()).free / 2**30
    print(dict(stage=STAGE, physical_cores=psutil.cpu_count(logical=False) if psutil else None, mode=mode, period=[str(start),str(end)], CPU=cpu_name,
               cores=cores, ram_total_GiB=round(ram.total/2**30,2) if ram else None,
               ram_available_GiB=round(avail,2), disk_available_GiB=round(free_data,2),
               Python=platform.python_version(), Java=probe(['java','-version']),
               PySpark=bool(find_spec('pyspark')), Docker=probe(['docker','--version']),
               WSL2='microsoft' in platform.release().lower() or probe(['wsl.exe','--list','--verbose'])!='indisponible',
               master=f'local[{workers}]', shuffle_partitions=shuffle_partitions,
               scratch=str(CFG['scratch'])))
    spark = None
    if mode != 'SNAPSHOT':
        if os.name == 'nt':
            raise RuntimeError(
                'Le notebook utilise un noyau Windows. Dans VS Code, exécuter '
                '« WSL: Reopen Folder in WSL », puis sélectionner le noyau '
                'Python (XAUUSD PySpark WSL2).'
            )
        if not find_spec('pyspark'):
            raise RuntimeError(
                'PySpark est absent du noyau sélectionné. Choisir le noyau '
                'Python (XAUUSD PySpark WSL2) dans VS Code.'
            )
        from pyspark.sql import SparkSession, Window, functions as F, types as T
        from pyspark import StorageLevel
        CFG['scratch'].mkdir(parents=True, exist_ok=True)
        os.environ['TZ']='UTC'
        import time
        if hasattr(time,'tzset'):
            time.tzset()
        os.environ.setdefault('SPARK_LOCAL_IP','127.0.0.1')
        os.environ.setdefault('PYSPARK_PYTHON',sys.executable)
        spark = SparkSession.builder.master(f'local[{workers}]').appName(f'XAUUSD {STAGE}').config(
            map=spark_options).getOrCreate()
        spark.sparkContext.setLogLevel('ERROR')
        print(f'Spark {spark.version} · UI {spark.sparkContext.uiWebUrl}')

    def read_json(path, default=None):
        return json.loads(path.read_text(encoding='utf-8-sig')) if path.is_file() else default

    def put_json(path, value):
        path.parent.mkdir(parents=True,exist_ok=True)
        temp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False)+'\n', encoding='utf8')
        temp.replace(path)

    def hash_file(path):
        # Sur WSL, un gros fichier déjà sur NTFS est haché par Windows sans traverser DrvFS octet par octet.
        if (path.stat().st_size>=2**30 and re.match(r'^/mnt/[a-z]/',str(path))
            and shutil.which('powershell.exe') and shutil.which('wslpath')):
            import base64
            try:
                win = subprocess.check_output(['wslpath','-w',str(path)],text=True,timeout=10).strip()
                command = "$ErrorActionPreference='Stop'; $s=[System.IO.File]::OpenRead('" + win.replace("'","''") + "'); try { $sha=[System.Security.Cryptography.SHA256]::Create(); [Console]::WriteLine([BitConverter]::ToString($sha.ComputeHash($s)).Replace('-','')) } finally { $s.Dispose() }"
                encoded = base64.b64encode(command.encode('utf-16-le')).decode('ascii')
                raw = subprocess.check_output(['powershell.exe','-NoProfile','-NonInteractive',
                                              '-EncodedCommand',encoded],stderr=subprocess.DEVNULL,timeout=900)
                match=re.search(rb'(?i)[0-9a-f]{64}',raw)
                if match:
                    return match.group().decode('ascii').lower()
            except (OSError,subprocess.SubprocessError):
                pass
        with path.open('rb') as stream:
            from hashlib import file_digest
            return file_digest(stream,'sha256').hexdigest()

    def digest(value):
        return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

    key_config = {k: sorted(v) if isinstance(v,set) else v for k,v in CFG.items()
                  if k not in {'mode','resume_mode','root','scratch','steps','benchmark_full','benchmark_levels','start','end'}}
    run_key = digest([key_config,str(start),str(end),'xauusd-spark-notebooks-v1'])

    def manifest_path(name):
        return layout.manifest_dir(manifest_stage(name)) / (name + '.json')

    def manifest(name):
        return read_json(manifest_path(name), {})

    def current_run_key():
        return run_key

    def set_run_key(value):
        nonlocal run_key
        run_key = value

    def completed(name):
        state = manifest(name)
        return state.get('run_key') == run_key and state.get('status') == 'complete'

    def status(name):
        record = manifest(name)
        say(f"**{name}** · {record.get('status','aucun résultat sauvegardé')}.")
        if record:
            print({k:v for k,v in record.items() if k not in {'run_key','files','schema'}})

    def require(name, path):
        if not completed(name) or not path.is_dir() or read_json(path/'_pipeline.json', {}).get('run_key') != run_key:
            raise RuntimeError(f'Checkpoint {name} absent ou incompatible : {path}')
        return spark.read.parquet(str(path))

    def publish(df, path, partition=()):
        if path.exists():
            if read_json(path/'_pipeline.json',{}).get('run_key')==run_key and (path/'_SUCCESS').exists():
                return
            raise FileExistsError(f'Résultat existant sans manifeste compatible : {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f'.{path.name}.{uuid4().hex}.pending')
        writer = df.write.mode('errorifexists').option('compression','zstd')
        if partition:
            writer = writer.partitionBy(*partition)
        writer.parquet(str(tmp))
        if not (tmp / '_SUCCESS').exists():
            raise RuntimeError(f'Écriture Spark incomplète : {tmp}')
        put_json(tmp/'_pipeline.json',{'run_key':run_key})
        tmp.rename(path)

    def finish(name, **stats):
        put_json(manifest_path(name), {'run_key':run_key,'status':'complete','elapsed_run_seconds':round(perf_counter()-started_at,3),**stats})
        status(name)

    BRONZE_PROFILE = layout.artifact('bronze', 'profile', 'bronze/profile')
    NORM = layout.artifact('silver', 'normalized_sources', 'silver/normalized_sources')
    QUAR = layout.artifact('silver', 'quarantine', 'quarantine/spark_xauusd')
    TICKS = layout.artifact('silver', 'ticks', 'silver/ticks')
    BARS = layout.artifact('silver', 'bars', 'silver/bars')
    GOLD = layout.artifact('gold', 'features', 'gold/features')
    BUILT = layout.artifact('dataset', 'spark_xauusd', 'datasets/spark_xauusd')
    say(f'**{STAGE.upper()}** ? Run `{run_id}` ? {mode} ? {start:%d/%m/%Y} au {end-timedelta(days=1):%d/%m/%Y}.')

    def source_signature(items):
        inventory = []
        for item in items:
            relative = item['source_file_id']
            path = source_path(relative)
            st = path.stat() if path.is_file() else None
            inventory.append([relative, item.get('sha256'), st.st_size if st else None, st.st_mtime_ns if st else None])
        proof = source_path('reports/preuves_decimales_2021-01-05.json')
        return digest([inventory, hash_file(proof) if proof.exists() else None])

    def load_bronze():
        nonlocal run_key
        contract = read_json(layout.report_dir('bronze')/'catalogue_bronze.json', {})
        if not contract or contract.get('version') != 1 or contract.get('base_key') != run_key:
            if mode == 'SNAPSHOT':
                return {}
            raise RuntimeError('Catalogue Bronze absent ou incompatible. Exécuter 01_Bronze avec le même périmètre.')
        if mode != 'SNAPSHOT' and source_signature(contract['sources']) != contract['sources_key']:
            raise RuntimeError('Inventaire source modifié depuis Bronze.')
        run_key = digest([run_key, contract['sources_key']])
        if mode != 'SNAPSHOT' and not completed('bronze'):
            raise RuntimeError('Audit Bronze incomplet dans ce périmètre.')
        print('Catalogue Bronze compatible', len(contract['sources']), 'fichiers')
        return contract

    def size_of(path):
        return sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) if path.exists() else 0

    def stages():
        from urllib.parse import quote
        from urllib.request import urlopen
        try:
            app = quote(spark.sparkContext.applicationId)
            with urlopen(f'{spark.sparkContext.uiWebUrl}/api/v1/applications/{app}/stages',timeout=3) as stream:
                return {row['stageId']:row for row in json.load(stream)}
        except (OSError, ValueError):
            return None

    def stage_metrics():
        observed = stages() if spark else None
        if observed is None:
            print('Spark UI : métriques de tâches indisponibles.')
            return {}
        fields = ('numTasks','numFailedTasks','executorCpuTime','jvmGcTime',
                  'shuffleReadBytes','shuffleWriteBytes','diskBytesSpilled','memoryBytesSpilled')
        return {'stages':len(observed), **{
            key:sum(value[key] for value in observed.values() if key in value)
            if any(key in value for value in observed.values()) else None
            for key in fields}}

    def stage_report():
        groups = {
            'bronze': ('bronze',),
            'silver': ('normalized','silver','validation','bars'),
            'gold': ('gold','causality','catalogue_features'),
            'dataset': ('dataset',),
        }
        stats = {name:manifest(name) for name in groups[STAGE]}
        valid = {name:rec for name,rec in stats.items() if rec.get('run_key')==run_key}
        metrics = stage_metrics()
        if spark:
            put_json(reports/f'observabilite_{STAGE}.json', {
                'run_key':run_key, 'ui':spark.sparkContext.uiWebUrl,
                'seconds':round(perf_counter()-started_at,3), 'metrics':metrics})
        print('Métriques Spark UI',metrics)
        for name, record in stats.items():
            print(name, record if name in valid else 'non exécuté ou incompatible')

    period_label = f'{run_mode} · {start:%d/%m/%Y} au {end-timedelta(days=1):%d/%m/%Y}'
    mib = 2**20

    def completed_parts(prefix):
        result=[]
        for path in sorted(layout.manifest_dir(manifest_stage(prefix)).glob(prefix+'*.json')):
            state=read_json(path,{})
            if state.get('status')=='complete' and state.get('run_key')==run_key:
                result.append((path.stem.removeprefix(prefix),state))
        return result

    def timeline(ax):
        locator=mdates.AutoDateLocator(minticks=3,maxticks=10)
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

    def figure(fig, description):
        display(fig)
        plt.close(fig)
        say(description)

    def chart_title(title):
        return f'{title}\n{period_label}'

    def panel_grid(count, width=4.2, height=2.9):
        cols=min(3,count)
        return plt.subplots(math.ceil(count/cols),cols,figsize=(width*cols,height*math.ceil(count/cols)),
                            layout='constrained',squeeze=False)

    def log_heatmap(ax, rows, years, title, unit):
        values=[[math.log10(1+rows[(year,m)]) if (year,m) in rows else math.nan for m in range(1,13)] for year in years]
        cmap=plt.colormaps['viridis'].with_extremes(bad='#e6e9ee')
        image=ax.imshow(values,aspect='auto',interpolation='nearest',cmap=cmap)
        ax.set(title=title, xlabel='Mois',ylabel='Année',xticks=range(12),xticklabels=range(1,13),
               yticks=range(len(years)),yticklabels=years)
        ax.figure.colorbar(image,ax=ax,label=f'log10(1 + {unit})')

    def arrow_parquet():
        try:
            import pyarrow.parquet as pq
            return pq
        except ImportError:
            print('PyArrow indisponible dans ce noyau. Les graphiques fondés sur les Parquet nécessitent PyArrow.')
            return None

    def parquet_years(path, column):
        # Les statistiques Parquet évitent la lecture des colonnes numériques. Lire l’horodatage
        # seulement si le groupe chevauche une année ou ne publie pas de bornes exploitables.
        pq=arrow_parquet()
        years=Counter()
        files=[]
        if pq is None:
            return years, files
        for item in sorted(path.rglob('*.parquet')):
            pf=pq.ParquetFile(item)
            if column not in pf.schema_arrow.names:
                continue
            size=item.stat().st_size
            count=pf.metadata.num_rows
            files.append((count,size))
            for i in range(pf.metadata.num_row_groups):
                group=pf.metadata.row_group(i)
                stats=next((group.column(j).statistics for j in range(group.num_columns)
                            if group.column(j).path_in_schema==column),None)
                if stats is not None and stats.has_min_max and hasattr(stats.min,'year') and stats.min.year==stats.max.year:
                    years[stats.min.year]+=group.num_rows
                else:
                    col=pf.read_row_group(i,columns=[column])[column]
                    years.update(value.year for value in col.to_pylist() if value is not None)
        return years, files
    namespace = locals()
    exported = """
        CFG data layout run_id started_at mode run_mode start end free_data spark workers
        psutil spark_options active say read_json put_json hash_file digest manifest completed
        status require publish finish size_of BRONZE_PROFILE NORM QUAR TICKS BARS GOLD BUILT
        reports source_path source_signature load_bronze current_run_key set_run_key stage_report
        period_label mib completed_parts timeline figure chart_title panel_grid log_heatmap
        arrow_parquet parquet_years F T Window StorageLevel
    """.split()
    return {name: namespace[name] for name in exported if name in namespace}
