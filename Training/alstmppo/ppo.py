
import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Normal
from pathlib import Path
from tempfile import NamedTemporaryFile
import mlflow

from ..suivi_mlflow import configurer_mlflow
from ..suivi_mlflow import configurer_mlflow, enregistrer_version_dvc

from ..buffer import Buffer


def compute_gae(buffer, last_value=0.0,
                gamma=0.99, gae_lambda=0.95):

    # 1. Récupérer les expériences
    data = buffer.data
    n = len(data)

    # 2. Préparer les résultats
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)

    gae = 0.0
    next_value = float(last_value)

    # 3. Parcourir les expériences à l'envers
    for t in reversed(range(n)):

        reward = data[t]["reward"]
        value = data[t]["value"].item()
        done = data[t]["done"]

        # 4. Vérifier si l'épisode continue
        mask = 1.0 - float(done)

        # 5. Erreur de prédiction du Critic
        delta = reward + gamma * next_value * mask - value

        # 6. Calculer l'Advantage
        gae = delta + gamma * gae_lambda * mask * gae

        advantages[t] = gae

        # 7. Cible pour entraîner le Critic
        returns[t] = gae + value

        next_value = value

    return (
        torch.tensor(advantages),
        torch.tensor(returns)
    )


def update_ppo(model, optimizer, buffer, advantages, returns,
               clip_eps=0.2, epochs=4, mini_batch_size=64):

    device = next(model.parameters()).device

    if not buffer.data:
        raise ValueError("Le buffer est vide.")

    # 1. Récupérer les expériences collectées
    windows = torch.cat(
        [e["window"] for e in buffer.data], dim=0
    ).to(device)

    portfolios = torch.cat(
        [e["portfolio"] for e in buffer.data], dim=0
    ).to(device)

    raw_actions = torch.cat(
        [e["raw_action"] for e in buffer.data], dim=0
    ).to(device)

    old_log_probs = torch.cat(
        [e["log_prob"] for e in buffer.data], dim=0
    ).to(device)

    advantages = advantages.to(device)
    returns = returns.to(device)

    n = len(buffer.data)

    advantages = (
        (advantages - advantages.mean())
        / (advantages.std(unbiased=False) + 1e-8)
    )

    # 3. Entraîner plusieurs époques
    for epoch in range(epochs):

        # Mélanger les indices à chaque époque
        indices = torch.randperm(n, device=device)

        # 4. Former les mini-batches
        for start in range(0, n, mini_batch_size):

            batch_idx = indices[start:start + mini_batch_size]

            # Sélectionner les données du mini-batch
            batch_windows = windows[batch_idx]
            batch_portfolios = portfolios[batch_idx]
            batch_positions = [
                buffer.data[i]["positions"].to(device)
                for i in batch_idx.tolist()
            ]
            batch_raw_actions = raw_actions[batch_idx]
            batch_old_log_probs = old_log_probs[batch_idx]
            batch_advantages = advantages[batch_idx]
            batch_returns = returns[batch_idx]

            # 5. Recalculer H avec les poids actuels du LSTM
            mean, std, values = model(
                batch_windows,
                batch_portfolios,
                batch_positions
            )

            # 6. Nouvelle distribution
            dist = Normal(mean, std)

            # 7. Log-probabilité des ANCIENNES actions
            correction = 2 * (
                math.log(2)
                - batch_raw_actions
                - F.softplus(-2 * batch_raw_actions)
            )

            new_log_probs = (
                dist.log_prob(batch_raw_actions) - correction
            ).sum(dim=1)

            # 8. Ratio PPO
            ratio = torch.exp(
                new_log_probs - batch_old_log_probs
            )

            # 9. Loss Actor
            surr1 = ratio * batch_advantages

            surr2 = torch.clamp(
                ratio,
                1 - clip_eps,
                1 + clip_eps
            ) * batch_advantages

            actor_loss = -torch.min(surr1, surr2).mean()

            # 10. Loss Critic
            critic_loss = (
                (values.squeeze(1) - batch_returns) ** 2
            ).mean()

            # 11. Loss totale
            loss = actor_loss + critic_loss

            # 12. Mettre à jour les poids
            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=0.5
            )

            optimizer.step()

    return actor_loss.item(), critic_loss.item()



def train_ppo(model, env, epochs=1, rollout_steps=512,
              resume=False, csv_path=None,
              checkpoint_path=None, max_updates=None):

    device = next(model.parameters()).device

    optimizer = torch.optim.Adam(
        model.parameters(), lr=3e-4
    )

    buffer = Buffer()
    update = 0

    # 0. Checkpoint du portefeuille en dollars
    chemin = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else Path(__file__).resolve().parent / "checkpoints" / "dernier_gold_value.pt"
    )

    if csv_path is None:
        raise ValueError("csv_path est obligatoire pour vérifier DVC.")

    if max_updates is not None and max_updates < 1:
        raise ValueError("max_updates doit être positif.")

    start_passage = 0
    reprendre_episode = False
    checkpoint = None

    # 0.1 Reprendre depuis le dernier checkpoint
    if resume:

        if not chemin.exists():
            raise FileNotFoundError(
                f"Checkpoint introuvable : {chemin}"
            )

        # Charger uniquement un checkpoint local de confiance
        checkpoint = torch.load(
            chemin,
            map_location="cpu",
            weights_only=False
        )

        if checkpoint.get("portfolio_state") != "gold_value":
            raise ValueError(
                "Ce checkpoint utilise un autre State. "
                "La reprise exige un checkpoint gold_value."
            )

        # Vérifier la compatibilité des données
        if (
            checkpoint["env_start"] != env.start
            or checkpoint["env_end"] != env.end
            or checkpoint["data_length"] != len(env.features)
        ):
            raise ValueError(
                "Le découpage des données ne correspond "
                "pas au checkpoint."
            )

        # Restaurer les poids du modèle
        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # Restaurer l'optimiseur Adam
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        # Restaurer la progression
        update = checkpoint["update"]
        start_passage = checkpoint["passage"]

        # Restaurer les états aléatoires
        random.setstate(checkpoint["python_rng_state"])
        np.random.set_state(checkpoint["numpy_rng_state"])
        torch.set_rng_state(checkpoint["torch_rng_state"])

        if (
            torch.cuda.is_available()
            and checkpoint["cuda_rng_state_all"] is not None
        ):
            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state_all"]
            )

        # Reprendre le passage en cours si non terminé
        if not checkpoint["done"]:

            env.t = checkpoint["env_t"]
            env.portfolio = checkpoint["portfolio"]

            reprendre_episode = True

        print(
            f"Checkpoint restauré | "
            f"Update {update} | "
            f"Passage "
            f"{start_passage + 1 if reprendre_episode else start_passage}"
        )

    # 0.3 Configurer MLflow
    configurer_mlflow()

    # Reprendre le même run MLflow si disponible
    ancien_run_id = (
        checkpoint.get("mlflow_run_id")
        if checkpoint is not None
        else None
    )

    if ancien_run_id:

        run_mlflow = mlflow.start_run(
            run_id=ancien_run_id
        )

    else:

        run_mlflow = mlflow.start_run(
            run_name="ALSTM_PPO_entrainement"
        )

        # Enregistrer les paramètres une seule fois
        mlflow.log_params({
            "architecture": "ALSTM_Attention_DeepSets_PPO",
            "portfolio_state": "gold_value",
            "dataset_csv": str(csv_path),
            "epochs": epochs,
            "rollout_steps": rollout_steps,
            "mini_batch_size": 64,
            "ppo_epochs": 4,
            "learning_rate": 0.0003,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_eps": 0.2,
            "capital_initial": 10000,
            "bougies_entrainement": len(env.features),
            "device": str(device)
        })

    # Le contexte ferme le run à la fin
    with run_mlflow as run:

        id_mlflow = run.info.run_id

        print(f"MLflow Run ID : {id_mlflow}")

        # 0.4 Vérifier le CSV et enregistrer sa version DVC
        version_dvc = enregistrer_version_dvc(csv_path)

        # 0.5 Vérifier le dataset lors d'une reprise
        if resume and checkpoint is not None:

            version_checkpoint = checkpoint.get(
                "dataset_dvc_md5"
            )

            if version_checkpoint is None:
                raise ValueError(
                    "Checkpoint sans version DVC. Reprise refusée. "
                    "Utilise un nouveau checkpoint de test."
                )

            if version_checkpoint != version_dvc:

                raise ValueError(
                    "Le dataset a changé depuis le checkpoint. "
                    f"Version attendue : {version_checkpoint}. "
                    f"Version actuelle : {version_dvc}. "
                    "Reprise refusée."
                )

        # Vérifier DVC AVANT de conclure que l'entraînement est fini
        if start_passage >= epochs:
            print("Entraînement déjà terminé (DVC vérifié).")
            return model

        # max_updates est un total, y compris après --resume
        if max_updates is not None and update >= max_updates:
            print(f"Limite de {max_updates} updates déjà atteinte.")
            return model

        # 1. Parcourir les données chronologiquement
        for passage in range(start_passage, epochs):

            if reprendre_episode:

                # Continuer sans réinitialiser le portefeuille
                window, portfolio, positions = env.get_observation()

                reprendre_episode = False

            else:

                # Nouveau passage complet
                window, portfolio, positions = env.reset()

            done = False

            while not done:

                # 2. Collecter jusqu'à 512 expériences
                for step in range(rollout_steps):

                    window_device = window.to(device)

                    portfolio_device = portfolio.to(device)

                    positions_device = [
                        p.to(device) for p in positions
                    ]

                    # Action avec la politique actuelle
                    action, raw_action, log_prob, value = model.act(
                        window_device,
                        portfolio_device,
                        positions_device
                    )

                    # Exécuter l'action
                    next_window, next_portfolio, next_positions, reward, done = env.step(
                        action.item()
                    )

                    # Enregistrer l'expérience
                    buffer.add(
                        window_device,
                        portfolio_device,
                        positions_device,
                        raw_action,
                        log_prob,
                        value,
                        reward,
                        done
                    )

                    window, portfolio, positions = (
                        next_window,
                        next_portfolio,
                        next_positions
                    )

                    if done:
                        break

                # 3. Estimer la valeur du prochain état
                with torch.no_grad():

                    if done:

                        last_value = 0.0

                    else:

                        _, _, next_value = model(
                            window.to(device),
                            portfolio.to(device),
                            [p.to(device) for p in positions]
                        )

                        last_value = next_value.item()

                # 4. Calculer GAE une seule fois
                advantages, returns = compute_gae(
                    buffer,
                    last_value=last_value
                )

                # 4.1 Calculer les métriques du rollout
                nombre_experiences = len(buffer.data)

                reward_moyen = sum(
                    e["reward"] for e in buffer.data
                ) / nombre_experiences

                # 5. Entraîner PPO
                actor_loss, critic_loss = update_ppo(
                    model,
                    optimizer,
                    buffer,
                    advantages,
                    returns,
                    epochs=4,
                    mini_batch_size=64
                )

                # 6. Vider les expériences utilisées
                buffer.clear()
                update += 1

                # 6.1 Enregistrer les métriques dans MLflow
                mlflow.log_metrics({

                    "train_actor_loss": float(actor_loss),

                    "train_critic_loss": float(critic_loss),

                    "train_reward_moyen": float(reward_moyen),

                    "train_equity": float(
                        env.portfolio["equity"]
                    ),

                    "train_cash": float(
                        env.portfolio["cash"]
                    ),

                    "train_gold_value": float(
                        env.portfolio["gold_value"]
                    ),

                    "train_transactions": len(
                        env.portfolio["transactions"]
                    ),

                    "train_positions_ouvertes": len(
                        env.portfolio["positions"]
                    ),

                    "train_progression_pct": (
                        100 * (env.t - env.start)
                        / (env.end - env.start)
                    )

                }, step=update)

                # 7. Préparer le checkpoint
                checkpoint = {

                    "model_state_dict": model.state_dict(),

                    "optimizer_state_dict": optimizer.state_dict(),

                    # Progression de l'entraînement
                    "update": update,

                    "passage": (
                        passage + 1 if done else passage
                    ),

                    "done": done,

                    "env_t": env.t,

                    # Portefeuille et positions ouvertes
                    "portfolio_state": "gold_value",
                    "portfolio": env.portfolio,

                    # Vérification du découpage
                    "env_start": env.start,

                    "env_end": env.end,

                    "data_length": len(env.features),

                    # Identifiant MLflow
                    "mlflow_run_id": id_mlflow,

                    # Version exacte du dataset DVC
                    "dataset_dvc_md5": version_dvc,

                    # États aléatoires
                    "python_rng_state": random.getstate(),

                    "numpy_rng_state": np.random.get_state(),

                    "torch_rng_state": torch.get_rng_state(),

                    "cuda_rng_state_all": (
                        torch.cuda.get_rng_state_all()
                        if torch.cuda.is_available()
                        else None
                    )
                }

                # 8. Sauvegarde atomique sur le disque
                chemin.parent.mkdir(
                    parents=True,
                    exist_ok=True
                )

                with NamedTemporaryFile(
                    dir=chemin.parent,
                    suffix=".tmp",
                    delete=False
                ) as fichier:

                    temporaire = Path(fichier.name)

                try:

                    torch.save(checkpoint, temporaire)

                    # Remplacer le dernier checkpoint valide
                    temporaire.replace(chemin)

                finally:

                    temporaire.unlink(missing_ok=True)

                # 9. Afficher la progression
                print(
                    f"Passage {passage + 1}/{epochs} | "
                    f"Update {update} | "
                    f"{step + 1} expériences | "
                    f"Actor loss: {actor_loss:.6f} | "
                    f"Critic loss: {critic_loss:.6f} | "
                    f"Reward moyen: {reward_moyen:.6f} | "
                    f"Equity: {env.portfolio['equity']:.2f} $ | "
                    f"Checkpoint sauvegardé | "
                    f"MLflow enregistré"
                )

                # Arrêt contrôlé APRÈS la sauvegarde du checkpoint
                if max_updates is not None and update >= max_updates:
                    print(f"Arrêt du test après {update} updates.")
                    return model

    return model
