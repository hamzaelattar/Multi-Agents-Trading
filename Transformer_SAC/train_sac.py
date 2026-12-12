
import torch
import numpy as np
import mlflow
import argparse
import json
import os
import pickle
import random
import shutil

import stable_baselines3

from pathlib import Path
from filelock import FileLock
# soft actor critic (SAC) algorithm for deep reinforcement learning
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

from .environment import TradingEnvSAC
from .feature_extractor import TradingFeatureExtractor
from .dataset_transformers import (
    DATA_PATH, HORIZONS, M1_DATA_PATH, M1_HORIZONS, charger_datasets, charger_datasets_m1,
)


from .transformers import M1_CHECKPOINT_DIR
from .telemetrie_sac import decision, enregistrer_decisions, statistiques


EPISODE_STEPS = 8192
LEARNING_STARTS = 10_000
BUFFER_SIZE = 100_000
BATCH_SIZE = 256
TRAIN_FREQ = 32
GRADIENT_STEPS = 1
LEARNING_RATE = 3e-4
GAMMA = 0.99
TAU = 0.005
LOG_FREQ = 512
DECISIONS_ARTIFACT_FREQ = 32_768
EVAL_FREQ = 200_000
N_VALIDATION_BLOCKS = 8
SEED = 42
CHECKPOINT_EVERY = 5
CHECKPOINTS_TO_KEEP = 2
CHECKPOINT_ROOT = Path(__file__).resolve().parent.parent / "checkpoints_sac"


policy_kwargs = dict(
    features_extractor_class=TradingFeatureExtractor,
    share_features_extractor=False,
    net_arch=dict(
        pi=[256, 256],
        qf=[256, 256]
    ),
    activation_fn=torch.nn.ReLU
)


class TradingEnvParBlocs(TradingEnvSAC):

    def __init__(self, *args, episode_steps=8192, intervalles=None, **kwargs):

        super().__init__(*args, **kwargs)

        self.episode_steps = episode_steps

        self.debut_train = self.debut
        self.fin_train = self.fin

        if intervalles is None:
            intervalles = [(self.debut_train, self.fin_train)]
        self.blocs = decouper_blocs(intervalles, self.episode_steps)
        self.total_decisions = sum(fin - debut - 1 for debut, fin in self.blocs)

        if not self.blocs:
            raise ValueError("Aucun bloc disponible.")

        self.rng = np.random.default_rng(SEED)

        self.ordre_blocs = []
        self.numero_bloc = 0
        self.episodes_termines = 0

    def reset(self, *, seed=None, options=None):

        if seed is not None:

            self.rng = np.random.default_rng(seed)
            self.ordre_blocs = []
            self.numero_bloc = 0
            self.episodes_termines = 0

        if self.numero_bloc >= len(self.ordre_blocs):

            self.ordre_blocs = self.rng.permutation(
                len(self.blocs)
            ).tolist()

            self.numero_bloc = 0

        indice_bloc = self.ordre_blocs[self.numero_bloc]

        self.debut, self.fin = self.blocs[indice_bloc]

        self.numero_bloc += 1

        return super().reset(
            seed=seed,
            options=options
        )


    def step(self, action):

        resultat = super().step(action)

        if resultat[2] or resultat[3]:
            self.episodes_termines += 1

        return resultat

    def sauvegarder_etat(self):

        return {
            "debut": self.debut,
            "fin": self.fin,
            "t": self.t,
            "steps": self.steps,
            "done": self.done,
            "portfolio": self.portfolio,
            "ordre_blocs": self.ordre_blocs,
            "numero_bloc": self.numero_bloc,
            "episodes_termines": self.episodes_termines,
            "rng": self.rng.bit_generator.state,
            "np_random": self.np_random.bit_generator.state,
            "action_rng": self.action_space.np_random.bit_generator.state
        }

    def restaurer_etat(self, etat):

        for nom in (
            "debut", "fin", "t", "steps", "done", "portfolio",
            "ordre_blocs", "numero_bloc", "episodes_termines"
        ):
            setattr(self, nom, etat[nom])

        self.rng.bit_generator.state = etat["rng"]
        self.np_random.bit_generator.state = etat["np_random"]
        self.action_space.np_random.bit_generator.state = etat["action_rng"]

        if (self.debut, self.fin) not in self.blocs:
            raise ValueError("Bloc sauvegardé incompatible.")

        if not self.debut <= self.t < self.fin - 1 or self.done:
            raise ValueError("État de l'environnement invalide pour la reprise.")


def decouper_blocs(intervalles, taille_bloc):
    return [
        (t, min(t + taille_bloc + 1, fin))
        for debut, fin in intervalles
        for t in range(debut, fin - 1, taille_bloc)
    ]


def creer_env(dataset, entrainement=False, m1=False):

    features = dataset.features

    open_prices = features[:, 0].astype(np.float64)

    close_prices = dataset.close

    debut = int(dataset.indices[0])

    fin = (
        int(dataset.indices[-1])
        + max(HORIZONS.values())
        + 1
    )

    intervalles = None
    if m1:
        indices = dataset.indices
        coupures = np.flatnonzero(np.diff(indices) != 1) + 1
        intervalles = [
            (int(segment[0]), int(segment[-1]) + 1)
            for segment in np.split(indices, coupures)
            if len(segment) > 1
        ]
        if not intervalles:
            raise ValueError("Aucune transition M1 continue disponible.")
        debut, fin = intervalles[0][0], intervalles[-1][1]

    parametres = dict(
        features=features,
        open_prices=open_prices,
        close_prices=close_prices,
        debut=debut,
        fin=fin,
        capital_initial=10000.0,
        max_positions=20,
        frais=0.001,
        slippage=0.0005
    )

    if entrainement:

        env = TradingEnvParBlocs(
            **parametres,
            episode_steps=EPISODE_STEPS,
            intervalles=intervalles,
        )

    else:

        env = TradingEnvSAC(**parametres)

    env.bar_open_times_ns = getattr(dataset, "bar_open_times_ns", None)
    env.intervalles_m1 = intervalles
    env.data_path = M1_DATA_PATH if m1 else DATA_PATH
    return env


def preparer_environnements(m1=False):

    charger = charger_datasets_m1 if m1 else charger_datasets
    train, validation, test = charger()

    env_train = creer_env(
        train,
        entrainement=True,
        m1=m1,
    )

    env_val = creer_env(validation, m1=m1)

    env_test = creer_env(test, m1=m1)

    print("\n=== ENVIRONNEMENTS ===")

    print("Décisions Train :", env_train.total_decisions)
    print("Nombre de blocs Train :", len(env_train.blocs))
    print("Taille maximale épisode :", EPISODE_STEPS)

    print(
        "Décisions Validation :",
        sum(fin - debut - 1 for debut, fin in (
            env_val.intervalles_m1 or [(env_val.debut, env_val.fin)]
        ))
    )

    print(
        "Décisions Test :",
        sum(fin - debut - 1 for debut, fin in (
            env_test.intervalles_m1 or [(env_test.debut, env_test.fin)]
        ))
    )

    return env_train, env_val, env_test


class SACWithMLflow(SAC):

    def train(self, gradient_steps, batch_size=64):

        super().train(
            gradient_steps=gradient_steps,
            batch_size=batch_size
        )

        if (
            self.num_timesteps % LOG_FREQ == 0
            and mlflow.active_run() is not None
        ):

            metrics = {}

            for nom in [
                "train/actor_loss",
                "train/critic_loss",
                "train/ent_coef_loss",
                "train/ent_coef",
                "train/n_updates",
                "train/learning_rate"
            ]:

                if nom in self.logger.name_to_value:

                    metrics[nom] = float(
                        self.logger.name_to_value[nom]
                    )

            if metrics:

                mlflow.log_metrics(
                    metrics,
                    step=self.num_timesteps
                )


def conserver_transformers_m1(save_path):
    dossier = save_path / "transformers"
    dossier.mkdir(parents=True)
    params = {}
    with FileLock(str(M1_CHECKPOINT_DIR / "transformers_dernier.pt.lock"), timeout=0):
        for nom, horizon in M1_HORIZONS.items():
            source = M1_CHECKPOINT_DIR / f"transformer_{nom}_best.pt"
            checkpoint = torch.load(source, map_location="cpu", weights_only=True)
            if checkpoint["horizon"] != horizon:
                raise ValueError(f"Horizon incompatible : {source}")
            shutil.copyfile(source, dossier / source.name)
            params[f"transformer_{nom}_epoch"] = checkpoint["epoch"]
    mlflow.log_params(params)
    return dossier


def creer_agent_sac(env_train, checkpoint_dir=None):

    model = SACWithMLflow(
        policy="MultiInputPolicy",
        env=env_train,
        policy_kwargs={
            **policy_kwargs,
            "features_extractor_kwargs": {
                "inclure_horizon_60": getattr(env_train, "data_path", DATA_PATH) == M1_DATA_PATH,
                "checkpoint_dir": str(checkpoint_dir) if checkpoint_dir is not None else None,
            },
        },

        learning_rate=LEARNING_RATE,
        buffer_size=BUFFER_SIZE,
        learning_starts=LEARNING_STARTS,
        batch_size=BATCH_SIZE,

        gamma=GAMMA,
        tau=TAU,

        train_freq=TRAIN_FREQ,
        gradient_steps=GRADIENT_STEPS,

        ent_coef="auto",

        verbose=1,
        seed=SEED,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )

    return model


def enregistrer_parametres(model, env_train):

    mlflow.log_params({

        "algorithm": "SAC",
        "learning_rate": model.learning_rate,
        "buffer_size": model.buffer_size,
        "learning_starts": model.learning_starts,
        "batch_size": model.batch_size,
        "gamma": model.gamma,
        "tau": model.tau,
        "train_freq": model.train_freq.frequency,
        "gradient_steps": model.gradient_steps,
        "ent_coef": model.ent_coef,

        "capital_initial": env_train.capital_initial,
        "max_positions": env_train.max_positions,
        "frais": env_train.frais,
        "slippage": env_train.slippage,

        "window": 50,
        "n_features": 33,
        "features_dim": 196,

        "episode_steps": EPISODE_STEPS,
        "nombre_blocs_train": len(env_train.blocs),
        "total_decisions_train": env_train.total_decisions,
        "shuffle_blocks": True,

        "freeze_transformers": True,
        "share_features_extractor": False,

        "actor_architecture": "256-256",
        "critic_architecture": "256-256",

        "log_freq": LOG_FREQ,
        "seed": SEED,
        "device": str(model.device)
    })


def evaluer_agent(model, env, decisions=None):

    observation, _ = env.reset()

    done = False
    total_reward = 0.0
    sommet = env.capital_initial
    drawdown_max = 0.0

    while not done:

        action, _ = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward
        sommet = max(sommet, info["equity"])
        drawdown_max = max(drawdown_max, 1 - info["equity"] / sommet)
        if decisions is not None:
            decisions.append(decision(env, info, reward))

        done = terminated or truncated

    equity_finale = info["equity"]

    rendement = (
        equity_finale - env.capital_initial
    ) / env.capital_initial

    return {
        "total_reward": total_reward,
        "equity_finale": equity_finale,
        "rendement": rendement,
        "n_transactions": info["n_transactions"],
        "drawdown_max": drawdown_max,
    }


def creer_blocs_validation(
    env_val,
    nombre_blocs=N_VALIDATION_BLOCKS,
    taille_bloc=EPISODE_STEPS
):

    intervalles = getattr(env_val, "intervalles_m1", None)
    if intervalles is not None:
        plus_long = max(fin - debut - 1 for debut, fin in intervalles)
        taille_bloc = min(taille_bloc, plus_long)
        candidats = [
            (debut, fin)
            for debut, fin in decouper_blocs(intervalles, taille_bloc)
            if fin - debut - 1 == taille_bloc
        ]
        nombre = min(nombre_blocs, len(candidats))
        selection = np.linspace(0, len(candidats) - 1, nombre, dtype=int)
        return [candidats[index] for index in selection]

    debut = env_val.debut
    fin = env_val.fin

    total_decisions = fin - debut - 1

    if total_decisions <= 0:
        raise ValueError("Validation vide.")

    taille_bloc = min(
        taille_bloc,
        total_decisions
    )

    nombre_blocs = min(
        nombre_blocs,
        total_decisions // taille_bloc
    )

    debuts = np.linspace(
        debut,
        fin - taille_bloc - 1,
        num=nombre_blocs,
        dtype=np.int64
    )

    blocs = []

    for debut_bloc in debuts:

        blocs.append((
            int(debut_bloc),
            int(debut_bloc + taille_bloc + 1)
        ))

    return blocs


def evaluer_validation(model, env_val, blocs, decisions=None):

    resultats = []

    debut_original = env_val.debut
    fin_original = env_val.fin

    try:

        for bloc, (debut_bloc, fin_bloc) in enumerate(blocs, start=1):
            decisions_bloc = [] if decisions is not None else None

            env_val.debut = debut_bloc
            env_val.fin = fin_bloc

            resultat = evaluer_agent(model, env_val, decisions=decisions_bloc)
            if decisions_bloc is not None:
                for ordre in decisions_bloc:
                    ordre["bloc"] = bloc
                decisions.extend(decisions_bloc)
            resultats.append(resultat)

    finally:

        env_val.debut = debut_original
        env_val.fin = fin_original

    return {

        "total_reward": float(np.mean([
            r["total_reward"] for r in resultats
        ])),

        "equity_finale": float(np.mean([
            r["equity_finale"] for r in resultats
        ])),

        "rendement": float(np.mean([
            r["rendement"] for r in resultats
        ])),

        "drawdown_max": max(r["drawdown_max"] for r in resultats),
        "n_transactions": int(sum(
            r["n_transactions"] for r in resultats
        ))
    }


class ValidationCallback(BaseCallback):

    def __init__(
        self,
        env_val,
        eval_freq=EVAL_FREQ,
        save_path="checkpoints_sac",
        nombre_blocs=N_VALIDATION_BLOCKS,
        taille_bloc=EPISODE_STEPS
    ):

        super().__init__()

        self.env_val = env_val
        self.eval_freq = eval_freq

        self.save_path = Path(save_path)

        self.save_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.blocs_validation = creer_blocs_validation(
            env_val,
            nombre_blocs,
            taille_bloc
        )

        self.best_rendement = -float("inf")

        self.derniere_validation = -1
        self.decisions_train = []
        self.debut_fenetre_train = 0

    def _on_training_start(self):
        self.dossier_train = f"train_decisions/depuis_{self.num_timesteps:012d}"

    def consigner_fenetre_train(self):
        fenetre = self.decisions_train[self.debut_fenetre_train:]
        mlflow.log_metrics({
            f"train_decision_{cle}": valeur for cle, valeur in statistiques(fenetre).items()
        }, step=self.num_timesteps)
        self.debut_fenetre_train = len(self.decisions_train)

    def publier_decisions_train(self):
        if self.decisions_train:
            debut = self.decisions_train[0]["step"]
            fin = self.decisions_train[-1]["step"]
            enregistrer_decisions(self.decisions_train, self.dossier_train, f"{debut:012d}_{fin:012d}")
            self.decisions_train.clear()
            self.debut_fenetre_train = 0

    def valider(self):

        decisions_val = []
        resultats = evaluer_validation(
            self.model, self.env_val, self.blocs_validation, decisions=decisions_val
        )
        enregistrer_decisions(decisions_val, "validation_decisions", f"step_{self.num_timesteps:012d}")

        rendement = resultats["rendement"]

        mlflow.log_metrics({

            "val_reward": resultats["total_reward"],
            "val_equity": resultats["equity_finale"],
            "val_rendement": rendement,
            "val_transactions": resultats["n_transactions"],
            "val_drawdown_max": resultats["drawdown_max"],
            **{f"val_decision_{cle}": valeur for cle, valeur in statistiques(decisions_val).items()},

        }, step=self.num_timesteps)

        print("\n=== VALIDATION ===")
        print("Timestep :", self.num_timesteps)
        print("Equity moyenne :", resultats["equity_finale"])
        print("Reward moyenne :", resultats["total_reward"])
        print("Rendement moyen :", rendement * 100, "%")
        print("Transactions :", resultats["n_transactions"])

        if rendement > self.best_rendement:

            self.best_rendement = rendement

            sauvegarder_modele_atomique(
                self.model, self.save_path / "best_sac.zip"
            )

            print("Nouveau meilleur modèle sauvegardé !")

        self.derniere_validation = self.num_timesteps

    def _on_step(self):
        env = self.training_env.envs[0].unwrapped
        info = self.locals["infos"][0]
        ligne = decision(env, info, self.locals["rewards"][0])
        ligne["step"] = self.num_timesteps
        ligne["episode"] = env.episodes_termines + int(not self.locals["dones"][0])
        ligne["phase"] = "exploration_initiale" if self.num_timesteps <= self.model.learning_starts else "politique"
        self.decisions_train.append(ligne)
        if self.num_timesteps % LOG_FREQ == 0:
            self.consigner_fenetre_train()
        if self.num_timesteps % DECISIONS_ARTIFACT_FREQ == 0:
            self.publier_decisions_train()
        return True

    def _on_rollout_start(self):

        if (
            self.num_timesteps > 0
            and self.num_timesteps // self.eval_freq
            > max(0, self.derniere_validation) // self.eval_freq
        ):

            self.valider()

    def _on_training_end(self):

        if len(self.decisions_train) > self.debut_fenetre_train:
            self.consigner_fenetre_train()
        self.publier_decisions_train()
        if self.derniere_validation != self.num_timesteps:

            self.valider()



def sauvegarder_modele_atomique(model, chemin):

    chemin = Path(chemin)
    temporaire = chemin.with_name(chemin.stem + ".tmp.zip")
    model.save(str(temporaire))
    synchroniser_fichier(temporaire)
    os.replace(temporaire, chemin)


def synchroniser_fichier(chemin):

    with open(chemin, "rb+") as fichier:
        os.fsync(fichier.fileno())


def signature_donnees(env_train):

    fichier = getattr(env_train, "data_path", DATA_PATH).resolve()
    stat = fichier.stat()

    return {
        "data_path": str(fichier),
        "data_size": stat.st_size,
        "data_mtime_ns": stat.st_mtime_ns,
        "features_shape": env_train.features.shape,
        "debut": env_train.debut_train,
        "fin": env_train.fin_train,
        "episode_steps": env_train.episode_steps,
        "capital_initial": env_train.capital_initial,
        "max_positions": env_train.max_positions,
        "frais": env_train.frais,
        "slippage": env_train.slippage,
        "sb3_version": stable_baselines3.__version__
    }


def etat_aleatoire(model):

    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "action_space": model.action_space.np_random.bit_generator.state
    }


def restaurer_aleatoire(model, etat):

    random.setstate(etat["python"])
    np.random.set_state(etat["numpy"])
    torch.set_rng_state(etat["torch"].cpu())

    if etat["cuda"] is not None and torch.cuda.is_available():
        if len(etat["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([x.cpu() for x in etat["cuda"]])
        else:
            print("Attention : configuration CUDA différente.")

    model.action_space.np_random.bit_generator.state = etat["action_space"]


def lister_checkpoints(save_path):

    return sorted(
        (p for p in Path(save_path).glob("checkpoint_*")
         if p.is_dir() and p.name.removeprefix("checkpoint_").isdigit()
         and (p / "training_state.pkl").is_file()),
        key=lambda p: int(p.name.removeprefix("checkpoint_")),
        reverse=True
    )


class CheckpointCallback(BaseCallback):

    def __init__(self, env_train, validation, save_path, configuration):

        super().__init__()
        self.env_train = env_train
        self.validation = validation
        self.save_path = Path(save_path)
        self.configuration = configuration
        self.derniers_episodes = 0
        self.dernier_timestep = -1

    def sauvegarder(self):

        if self.dernier_timestep == self.num_timesteps:
            return

        destination = self.save_path / f"checkpoint_{self.num_timesteps:012d}"

        with FileLock(str(self.save_path / ".checkpoint.lock"), timeout=0):
            self.ecrire_checkpoint(destination)
            for ancien in lister_checkpoints(self.save_path)[CHECKPOINTS_TO_KEEP:]:
                shutil.rmtree(ancien, ignore_errors=True)

        self.derniers_episodes = self.env_train.episodes_termines
        self.dernier_timestep = self.num_timesteps
        print("Checkpoint sauvegardé :", destination)

    def ecrire_checkpoint(self, destination):
        etat_final = destination / "training_state.pkl"
        if etat_final.is_file():
            raise FileExistsError(destination)
        destination.mkdir(exist_ok=True)
        try:
            monitor = self.model.get_env().envs[0]

            self.model.save(str(destination / "model.zip"))
            self.model.save_replay_buffer(str(destination / "replay_buffer.pkl"))

            meilleur = self.save_path / "best_sac.zip"

            if meilleur.is_file():
                shutil.copyfile(meilleur, destination / "best_sac.zip")
            else:
                (destination / "best_sac.zip").unlink(missing_ok=True)

            etat = {
                "version": 1,
                "run_id": self.configuration["run_id"],
                "configuration": self.configuration,
                "signature": signature_donnees(self.env_train),
                "num_timesteps": self.num_timesteps,
                "n_updates": self.model._n_updates,
                "env": self.env_train.sauvegarder_etat(),
                "monitor": {
                    nom: getattr(monitor, nom)
                    for nom in (
                        "rewards", "needs_reset", "total_steps",
                        "episode_returns", "episode_lengths",
                        "episode_times", "current_reset_info"
                    )
                },
                "aleatoire": etat_aleatoire(self.model),
                "best_rendement": self.validation.best_rendement,
                "derniere_validation": self.validation.derniere_validation,
                "blocs_validation": self.validation.blocs_validation,
                "fichiers": {
                    nom: (destination / nom).stat().st_size
                    for nom in ("model.zip", "replay_buffer.pkl", "best_sac.zip")
                    if (destination / nom).is_file()
                }
            }

            for nom in etat["fichiers"]:
                synchroniser_fichier(destination / nom)

            # Le fichier d'etat rend le checkpoint visible pour la reprise.
            etat_temporaire = destination / "training_state.pkl.tmp"
            with etat_temporaire.open("wb") as fichier:
                pickle.dump(etat, fichier, protocol=pickle.HIGHEST_PROTOCOL)
                fichier.flush()
                os.fsync(fichier.fileno())
            os.replace(etat_temporaire, etat_final)

        except BaseException:
            if not etat_final.is_file():
                shutil.rmtree(destination, ignore_errors=True)
            raise

    def _on_step(self):

        return True

    def _on_rollout_start(self):

        premier_checkpoint = self.dernier_timestep < 0 and self.num_timesteps > 0
        if (
            premier_checkpoint
            or self.env_train.episodes_termines - self.derniers_episodes
            >= self.configuration["checkpoint_every"]
        ):
            self.sauvegarder()

    def _on_training_end(self):

        self.sauvegarder()


def lire_etat_checkpoint(chemin):

    with open(chemin / "training_state.pkl", "rb") as fichier:
        etat = pickle.load(fichier)

    if etat["version"] != 1:
        raise ValueError("Version du checkpoint incompatible.")

    for nom in ("model.zip", "replay_buffer.pkl"):
        if nom not in etat["fichiers"]:
            raise ValueError(f"Fichier manquant : {nom}")

    for nom, taille in etat["fichiers"].items():
        if (chemin / nom).stat().st_size != taille or taille <= 0:
            raise ValueError(f"Checkpoint incomplet : {nom}")

    if int(chemin.name.removeprefix("checkpoint_")) != etat["num_timesteps"]:
        raise ValueError("Timestep du checkpoint incohérent.")

    return etat


def charger_checkpoint(env_train, save_path):

    erreurs = []

    for chemin in lister_checkpoints(save_path):

        model = None

        try:
            etat = lire_etat_checkpoint(chemin)

            if etat["signature"] != signature_donnees(env_train):
                raise ValueError("Dataset, configuration ou version SB3 modifié.")

            if etat["run_id"] != Path(save_path).name:
                raise ValueError("Identifiant MLflow incompatible.")

            model = SACWithMLflow.load(
                str(chemin / "model.zip"),
                env=env_train,
                device="cuda" if torch.cuda.is_available() else "cpu",
                force_reset=False
            )

            model.load_replay_buffer(str(chemin / "replay_buffer.pkl"))

            if (model.num_timesteps != etat["num_timesteps"]
                or model._n_updates != etat["n_updates"]):
                raise ValueError("Compteurs SAC incohérents.")

            env_train.restaurer_etat(etat["env"])

            observation = env_train.observation()

            if model._last_obs is None or any(
                not np.array_equal(model._last_obs[nom][0], valeur)
                for nom, valeur in observation.items()
            ):
                raise ValueError("Observation sauvegardée incohérente.")

            vec_env = model.get_env()
            monitor = vec_env.envs[0]

            for nom, valeur in etat["monitor"].items():
                setattr(monitor, nom, valeur)

            vec_env._reset_seeds()

            restaurer_aleatoire(model, etat["aleatoire"])

            print("Checkpoint chargé :", chemin)

            return model, etat, chemin

        except Exception as erreur:
            erreurs.append(f"{chemin.name}: {erreur}")
            print("Checkpoint ignoré :", erreurs[-1])
            del model

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError(
        "Aucun checkpoint valide. " + " | ".join(erreurs)
    )


def creer_callbacks(env_train, env_val, save_path, configuration):

    validation = ValidationCallback(
        env_val=env_val,
        eval_freq=configuration["eval_freq"],
        save_path=save_path,
        nombre_blocs=configuration["nombre_blocs_validation"],
        taille_bloc=configuration["taille_bloc_validation"]
    )

    checkpoint = CheckpointCallback(
        env_train, validation, save_path, configuration
    )

    return validation, checkpoint


def terminer_entrainement(model, save_path):

    sauvegarder_modele_atomique(model, save_path / "final_sac.zip")

    for nom in ("best_sac.zip", "final_sac.zip"):
        fichier = save_path / nom
        if fichier.is_file():
            mlflow.log_artifact(str(fichier), artifact_path="models")

    print("\nENTRAINEMENT TERMINÉ")


def tester_meilleur_modele(env_test, save_path, device, nombre_blocs=8, taille_bloc=512):
    blocs = creer_blocs_validation(env_test, nombre_blocs=nombre_blocs, taille_bloc=taille_bloc)
    model = SACWithMLflow.load(
        str(save_path / "best_sac.zip"), device=device, buffer_size=1
    )
    decisions_test = []
    resultat = evaluer_validation(model, env_test, blocs, decisions=decisions_test)
    resultat["diagnostic_actions"] = statistiques(decisions_test)
    enregistrer_decisions(decisions_test, "test", "decisions")
    resultat["achat_conservation"] = float(np.mean([
        env_test.close_prices[fin - 1]
        / (env_test.open_prices[debut + 1] * (1 + env_test.slippage) * (1 + env_test.frais))
        - 1
        for debut, fin in blocs
    ]))
    resultat["blocs"] = [{"debut": debut, "fin_exclue": fin} for debut, fin in blocs]
    resultat["decisions"] = len(decisions_test)
    contenu = json.dumps(resultat, indent=2)
    rapport = save_path / "metrics_test.json"
    rapport.write_text(contenu + "\n", encoding="utf-8")
    mlflow.log_artifact(str(rapport), artifact_path="test")
    mlflow.log_metrics({
        "test_rendement": resultat["rendement"],
        "test_achat_conservation": resultat["achat_conservation"],
        "test_equity": resultat["equity_finale"],
        "test_transactions": resultat["n_transactions"],
        "test_drawdown_max": resultat["drawdown_max"],
        **{f"test_decision_{cle}": valeur for cle, valeur in resultat["diagnostic_actions"].items()},
    })
    print("\n=== TEST ===")
    print(contenu)


def entrainer_agent(
    env_train,
    env_val,
    total_timesteps=None,
    eval_freq=EVAL_FREQ,
    nombre_blocs_validation=N_VALIDATION_BLOCKS,
    taille_bloc_validation=EPISODE_STEPS,
    checkpoint_every=CHECKPOINT_EVERY,
    env_test=None,
    epochs=None,
    nombre_blocs_test=8,
    taille_bloc_test=512,
):

    if total_timesteps is None:
        total_timesteps = env_train.total_decisions

    if min(total_timesteps, eval_freq, nombre_blocs_validation,
           taille_bloc_validation, checkpoint_every) <= 0:
        raise ValueError("Les paramètres doivent être strictement positifs.")

    mlflow.set_experiment("Transformer_SAC")

    with mlflow.start_run() as run:

        save_path = CHECKPOINT_ROOT / run.info.run_id
        dossier_transformers = None
        if getattr(env_train, "data_path", DATA_PATH) == M1_DATA_PATH:
            dossier_transformers = conserver_transformers_m1(save_path)
        model = creer_agent_sac(env_train, checkpoint_dir=dossier_transformers)
        enregistrer_parametres(model, env_train)

        configuration = {
            "run_id": run.info.run_id,
            "total_timesteps": total_timesteps,
            "eval_freq": eval_freq,
            "nombre_blocs_validation": nombre_blocs_validation,
            "taille_bloc_validation": taille_bloc_validation,
            "checkpoint_every": checkpoint_every,
            "nombre_blocs_test": nombre_blocs_test,
            "taille_bloc_test": taille_bloc_test,
            **({"epochs": epochs} if epochs is not None else {}),
        }

        mlflow.log_params({
            k: v for k, v in configuration.items() if k != "run_id"
        })

        validation, checkpoint = creer_callbacks(
            env_train, env_val, save_path, configuration
        )

        print("Run MLflow :", run.info.run_id)
        print("Dossier :", save_path)

        with FileLock(str(save_path / ".run.lock"), timeout=0):
            try:
                model.learn(
                    total_timesteps=total_timesteps,
                    callback=[validation, checkpoint]
                )
            except KeyboardInterrupt:
                print("\nEntraînement interrompu. Reprendre depuis le dernier checkpoint complet.")
                print("Run MLflow :", run.info.run_id)
                raise

            terminer_entrainement(model, save_path)
            if env_test is not None:
                tester_meilleur_modele(
                    env_test, save_path, model.device,
                    nombre_blocs=configuration.get("nombre_blocs_test", 8),
                    taille_bloc=configuration.get("taille_bloc_test", 512),
                )

    return model


def reprendre_entrainement(env_train, env_val, run_id, env_test=None):

    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Indique uniquement l'identifiant du run MLflow.")

    save_path = CHECKPOINT_ROOT / run_id
    with FileLock(str(save_path / ".run.lock"), timeout=0):
        model, etat, chemin = charger_checkpoint(env_train, save_path)
        configuration = etat["configuration"]

        validation, checkpoint = creer_callbacks(
            env_train, env_val, save_path, configuration
        )

        validation.best_rendement = etat["best_rendement"]
        validation.derniere_validation = etat["derniere_validation"]
        validation.blocs_validation = etat["blocs_validation"]
        checkpoint.derniers_episodes = env_train.episodes_termines
        checkpoint.dernier_timestep = model.num_timesteps

        meilleur = save_path / "best_sac.zip"
        if (chemin / "best_sac.zip").is_file():
            temporaire = save_path / "best_sac.restore.zip"
            shutil.copyfile(chemin / "best_sac.zip", temporaire)
            os.replace(temporaire, meilleur)
        elif meilleur.exists():
            meilleur.unlink()

        for ancien in lister_checkpoints(save_path):
            if int(ancien.name.removeprefix("checkpoint_")) > model.num_timesteps:
                ancien.rename(ancien.with_name("invalide_" + ancien.name + "_" + os.urandom(4).hex()))

        restant = max(0, configuration["total_timesteps"] - model.num_timesteps)

        print("Timesteps récupérés :", model.num_timesteps)
        print("Épisodes terminés :", env_train.episodes_termines)
        print("Timesteps restants :", restant)

        with mlflow.start_run(run_id=run_id):

            restaurer_aleatoire(model, etat["aleatoire"])

            if restant > 0:
                try:
                    model.learn(
                        total_timesteps=restant,
                        reset_num_timesteps=False,
                        callback=[validation, checkpoint]
                    )
                except KeyboardInterrupt:
                    print("\nEntraînement interrompu. Dernier checkpoint complet conservé.")
                    raise

            terminer_entrainement(model, save_path)
            if env_test is not None:
                tester_meilleur_modele(
                    env_test, save_path, model.device,
                    nombre_blocs=configuration.get("nombre_blocs_test", 8),
                    taille_bloc=configuration.get("taille_bloc_test", 512),
                )

    return model


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--m1", action="store_true", help="Utiliser le CSV M1 avec test automatique.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--epochs", type=int, metavar="N", help="Nombre de passes sur le train M1.")
    mode.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args()

    if args.epochs is not None and (not args.m1 or args.epochs < 1):
        parser.error("--epochs exige --m1 et un entier positif.")
    if args.m1:
        mlflow.set_tracking_uri(os.environ.get(
            "MLFLOW_TRACKING_URI",
            "sqlite:///" + (CHECKPOINT_ROOT.parent / "mlflow.db").as_posix(),
        ))
    env_train, env_val, env_test = preparer_environnements(m1=args.m1)
    test_m1 = env_test if args.m1 else None

    if args.resume:
        model = reprendre_entrainement(env_train, env_val, args.resume, env_test=test_m1)

    elif args.full or args.epochs is not None:
        epochs = args.epochs or 1
        options_m1 = dict(
            nombre_blocs_validation=16,
            taille_bloc_validation=1024,
            nombre_blocs_test=32,
            taille_bloc_test=1024,
        ) if args.m1 else {}
        model = entrainer_agent(
            env_train,
            env_val,
            total_timesteps=epochs * env_train.total_decisions,
            env_test=test_m1,
            epochs=epochs,
            **options_m1,
        )

    else:
        model = entrainer_agent(
            env_train,
            env_val,
            total_timesteps=20_000,
            eval_freq=15_000 if args.m1 else 10_000,
            nombre_blocs_validation=2,
            taille_bloc_validation=512,
            checkpoint_every=20 if args.m1 else 1,
            env_test=test_m1,
        )
