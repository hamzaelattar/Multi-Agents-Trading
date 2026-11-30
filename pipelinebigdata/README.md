# Pipeline Big Data XAUUSD

Dans VS Code, ouvrir le projet dans Ubuntu WSL2 et sélectionner le noyau **Python (XAUUSD PySpark WSL2)**. Exécuter les notebooks dans l’ordre avec **Tout exécuter**. Attendre que le notebook courant termine ses contrôles avant de passer au suivant.

| Étape | Entrée | Sorties sous `outputs/full_notebooks/` |
| --- | --- | --- |
| [01 Bronze](bronze/01_Bronze.ipynb) | Extractions brutes et preuves d’acquisition | Catalogue, profils mensuels et contrôles d’intégrité |
| [02 Silver](silver/02_Silver.ipynb) | Catalogue et profils Bronze | Ticks UTC, rejets, réconciliation et neuf horizons OHLCV |
| [03 Gold](gold/03_Gold.ipynb) | Ticks et bougies Silver | Variables causales, catalogue et profils numériques |
| [04 Dataset Builder](dataset_builder/04_Dataset_Builder.ipynb) | Parquet et catalogue Gold | Train, Validation, Test, scaler et bilan |

Le mode par défaut est `FULL`, du 1er janvier 2004 au 23 novembre 2026 inclus. Relancer un notebook FULL avec le même nom de run reprend ses checkpoints compatibles. Le mode `SNAPSHOT` consulte les résultats déjà publiés. Pour un autre périmètre, conserver les mêmes `XAUUSD_MODE`, `XAUUSD_RUN_LABEL` et bornes dans les quatre notebooks. Un pilote utilise `XAUUSD_MODE=PILOT`, `XAUUSD_FROM` et `XAUUSD_TO`, avec une borne finale UTC exclue.

`XAUUSD_DATASET_OPTIONS` accepte un objet JSON. `features` vaut `"all"` ou une liste de colonnes, `families` filtre le catalogue Gold, `lookback` fixe la taille de fenêtre et `scaler` accepte `standard`, `minmax`, `robust` et `none`.

## Arborescence

```text
pipelinebigdata/
├── airflow/
│   ├── dags/
│   │   └── xauusd.py
│   ├── run_notebook.py
│   └── start.sh
├── bronze/
│   ├── 01_Bronze.ipynb
│   ├── acquisition/
│   ├── audit/
│   ├── histdata/
│   ├── jforex/
│   └── preuves/
├── silver/
│   └── 02_Silver.ipynb
├── gold/
│   └── 03_Gold.ipynb
├── dataset_builder/
│   └── 04_Dataset_Builder.ipynb
└── shared/
    ├── bar_rollup.py
    ├── layout.py
    └── runtime.py
```

### Dossiers générés localement

Les sorties volumineuses restent dans les dossiers ci-dessous. `<run>` correspond notamment à `full_notebooks` ou `test_airflow_smoke_20261127`. Les dossiers de partition se créent selon la période et les horizons exécutés.

| Chemin | Sous-dossiers |
| --- | --- |
| `bronze/outputs/acquisition/` | `archives/`, `logs/`, `manifests/`, `quarantine/`, `recovered/`, `reports/`, `source_runs/` |
| `bronze/outputs/<run>/` | `manifests/`, `reports/`, `profile/chunk=…/` avec les profils `duplicates/`, `minutes/`, `order/`, `partitions/`, `quality/`, `repeated_timestamps/` |
| `silver/outputs/<run>/` | `manifests/`, `reports/`, `normalized_sources/chunk=…/`, `quarantine/`, `ticks/year=…/month=…/`, `bars/<horizon>/slice=…/year=…/month=…/` |
| `gold/outputs/<run>/` | `manifests/`, `reports/`, `features/<horizon>/` |
| `dataset_builder/outputs/<run>/` | `manifests/`, `reports/`, `spark_xauusd/split=train/`, `spark_xauusd/split=validation/`, `spark_xauusd/split=test/` |

Les bilans JSON publiés avant la réorganisation sont accessibles dans le [tag du run FULL](https://github.com/hamzaelattar/Multi-Agents-Trading/tree/xauusd-full-2026-11-30/pipelinebigdata/results/full_notebooks).

## Données et acquisition

Les extractions brutes du pipeline vivent dans `data/xauusd/`. Les archives, preuves et journaux d’acquisition sont sous `bronze/outputs/acquisition/`. Le [guide Bronze](bronze/README.md) décrit les collecteurs.

## Orchestration Airflow sous WSL2

Depuis Ubuntu WSL, lancer `bash pipelinebigdata/airflow/start.sh`. Le script installe Airflow dans un environnement séparé et utilise le noyau Jupyter `xauusd-spark` déjà configuré pour les notebooks. Pour un interpréteur Spark installé ailleurs, définir `XAUUSD_SPARK_PYTHON` avec le chemin absolu de son exécutable Python. Le compte qui lance Airflow doit voir le noyau `xauusd-spark` dans ses noyaux Jupyter.

Ouvrir [Airflow](http://localhost:8080), puis le DAG `xauusd_pipeline`. L’identifiant local est `admin` et le mot de passe généré se trouve dans `~/.local/share/xauusd-airflow/simple_auth_manager_passwords.json.generated`. Si Airflow est déjà lancé en tant que service, accéder directement à cette adresse.

- **Trigger** démarre un run manuel. Les paramètres `FULL` et `notebooks` reprennent le calcul historique existant. Le mode `TEST` lance un essai sur les jeux de test des notebooks, et le mode `PILOT` prend deux dates. Le paramètre `dataset_options` transmet les options JSON au Dataset Builder.
- **Grid**, **Graph** et **Logs** affichent l’état, les durées, les erreurs et les messages de progression de chaque étape. Les rapports d’analyse restent dans le dossier `outputs/<run>/reports/` de chaque étape.
- Mettre le DAG en pause suspend la planification des prochaines tâches. Une tâche Spark déjà lancée peut continuer jusqu’à sa fin. Réactiver le DAG pour laisser la suite démarrer.
- Après une erreur, Airflow retente la tâche deux fois. Si les tentatives sont épuisées, sélectionner **Clear** sur la tâche en échec et inclure les tâches aval bloquées pour relancer la suite dans le même run Airflow.
- Une tâche relancée réexécute son notebook et réutilise les checkpoints compatibles. Bronze reprend au premier mois incomplet et réutilise aussi les sorties Parquet déjà publiées pour ce mois. Conserver les paramètres, les entrées et les sorties du run. Exécuter un seul pipeline à la fois pour un même dossier de sortie, y compris depuis VS Code.
- La base Airflow et les logs persistent dans `~/.local/share/xauusd-airflow`. Sur un poste où le service `xauusd-airflow` est installé, ouvrir Ubuntu WSL après une coupure et vérifier le service avec `systemctl --user status xauusd-airflow`. Vérifier ensuite le run en cours dans **Grid**. Une perte du disque exige une sauvegarde des métadonnées Airflow et des dossiers de données et de sorties.

Cette installation utilise Airflow Standalone avec SQLite pour un poste WSL. Pour un serveur de production, utiliser une base PostgreSQL durable et des services supervisés.
