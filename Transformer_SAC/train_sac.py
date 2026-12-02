import torch
import numpy as np

from stable_baselines3 import SAC

from .environment import TradingEnvSAC
from .feature_extractor import TradingFeatureExtractor
from .dataset_transformers import charger_datasets, HORIZONS
from pathlib import Path
from stable_baselines3.common.callbacks import BaseCallback
import mlflow



policy_kwargs = dict(

    features_extractor_class=TradingFeatureExtractor,

    share_features_extractor=False,

    net_arch=dict(
        pi=[256, 256],
        qf=[256, 256]
    ),

    activation_fn=torch.nn.ReLU
)




def creer_env(dataset):

    features = dataset.features

    open_prices = features[:, 0].astype(np.float64)

    close_prices = dataset.close

    debut = int(dataset.indices[0])

    fin = (
        int(dataset.indices[-1])
        + max(HORIZONS.values())
        + 1
    )

    env = TradingEnvSAC(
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

    return env




def preparer_environnements():

    train, validation, test = charger_datasets()

    env_train = creer_env(train)

    env_val = creer_env(validation)

    env_test = creer_env(test)

    return env_train, env_val, env_test


class SACWithMLflow(SAC):

    def train(self, gradient_steps, batch_size=64):

        super().train(
            gradient_steps=gradient_steps,
            batch_size=batch_size
        )

        if self.num_timesteps % 500 == 0:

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


def creer_agent_sac(env_train):

    model = SAC(
        policy="MultiInputPolicy",
        env=env_train,
        policy_kwargs=policy_kwargs,

        learning_rate=3e-4,
        buffer_size=100_000,
        learning_starts=1000,
        batch_size=256,

        gamma=0.99,
        tau=0.005,

        train_freq=1,
        gradient_steps=1,

        ent_coef="auto",

        verbose=1,
        seed=42,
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

        "freeze_transformers": True,
        "share_features_extractor": False,

        "actor_architecture": "256-256",
        "critic_architecture": "256-256",

        "seed": 42,
        "device": str(model.device)
    })

def evaluer_agent(model, env):

    observation, _ = env.reset()

    done = False
    total_reward = 0.0

    while not done:

        action, _ = model.predict(
            observation,
            deterministic=True
        )

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        total_reward += reward

        done = terminated or truncated

    equity_finale = info["equity"]

    rendement = (
        equity_finale - env.capital_initial
    ) / env.capital_initial

    return {
        "total_reward": total_reward,
        "equity_finale": equity_finale,
        "rendement": rendement,
        "n_transactions": info["n_transactions"]
    }

class ValidationCallback(BaseCallback):

    def __init__(
        self,
        env_val,
        eval_freq=5000,
        save_path="checkpoints_sac"
    ):

        super().__init__()

        self.env_val = env_val
        self.eval_freq = eval_freq

        self.save_path = Path(save_path)
        self.save_path.mkdir(parents=True, exist_ok=True)

        self.best_rendement = -float("inf")

    def _on_step(self):

        if self.num_timesteps % self.eval_freq == 0:

            resultats = evaluer_agent(
                self.model,
                self.env_val
            )

            rendement = resultats["rendement"]
            mlflow.log_metrics({

                                    "val_reward": resultats["total_reward"],

                                    "val_equity": resultats["equity_finale"],

                                    "val_rendement": rendement,

                                    "val_transactions": resultats["n_transactions"]

                                }, step=self.num_timesteps)

            print("\n=== VALIDATION ===")
            print("Timestep :", self.num_timesteps)
            print("Equity :", resultats["equity_finale"])
            print("Reward :", resultats["total_reward"])
            print("Rendement :", rendement * 100, "%")
            print("Transactions :", resultats["n_transactions"])

            # Sauvegarder le meilleur modèle
            if rendement > self.best_rendement:

                self.best_rendement = rendement

                self.model.save(
                    str(self.save_path / "best_sac")
                )

                print("Nouveau meilleur modèle sauvegardé !")

        return True

def entrainer_agent(
    env_train,
    env_val,
    total_timesteps=100_000
):

    mlflow.set_experiment("Transformer_SAC")

    with mlflow.start_run() as run:

        # 1. Initialiser SAC
        model = creer_agent_sac(env_train)

        # 2. Enregistrer les hyperparamètres
        enregistrer_parametres(model, env_train)

        mlflow.log_param(
            "total_timesteps", total_timesteps
        )

        # 3. Créer le dossier de sauvegarde
        save_path = Path("checkpoints_sac") / run.info.run_id

        # 4. Initialiser le Callback
        callback = ValidationCallback(
            env_val=env_val,
            eval_freq=5000,
            save_path=save_path
        )

        # 5. Lancer l'entraînement
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback
        )

        # 6. Sauvegarder le modèle final
        model.save(str(save_path / "final_sac"))

        # 7. Enregistrer les modèles dans MLflow
        mlflow.log_artifacts(
            str(save_path),
            artifact_path="models"
        )

        print("\nENTRAINEMENT TERMINÉ")

    return model