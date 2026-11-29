
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from Chargeur_des_donnees.charger_donnees import FICHIER_DONNEES, charger_donnees
from . import ALSTM_PPO, TradingEnv, train_ppo


FICHIER_POIDS = Path(__file__).with_name("alstmppo_gold_value.pt")


def main():

    parser = argparse.ArgumentParser(
        description="Entraîner le modèle ALSTM-PPO avec MLflow et DVC."
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=FICHIER_DONNEES
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Nombre de passages complets sur l'historique d'entraînement"
    )

    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=512
    )

    parser.add_argument(
        "--sortie",
        type=Path,
        default=FICHIER_POIDS
    )

    # Reprendre depuis un checkpoint
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reprendre depuis le checkpoint sauvegardé"
    )

    # NOUVEAU : choisir le checkpoint
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Chemin du checkpoint PPO"
    )

    # NOUVEAU : limiter les updates pour les tests
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Nombre total maximal d'updates PPO"
    )

    args = parser.parse_args()

    if args.epochs < 1 or args.rollout_steps < 1:
        parser.error(
            "--epochs et --rollout-steps doivent être positifs."
        )

    if args.max_updates is not None and args.max_updates < 1:
        parser.error(
            "--max-updates doit être positif."
        )

    if not args.csv.is_file():
        parser.error(
            f"Fichier CSV introuvable : {args.csv}"
        )

    # 1. Charger les données
    features, opens, closes = charger_donnees(args.csv)

    # 2. Réserver les 20 % les plus récentes pour le test
    debut_test = len(features) * 80 // 100

    if debut_test < 51:
        raise ValueError(
            "Il faut au moins 51 bougies dans la période d'entraînement."
        )

    print(
        f"{debut_test} bougies pour l'entraînement et "
        f"{len(features) - debut_test} pour le test."
    )

    # 3. Créer l'environnement d'entraînement
    env = TradingEnv(
        features[:debut_test],
        opens[:debut_test],
        closes[:debut_test]
    )

    # 4. Choisir CPU ou GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Appareil utilisé : {device}")

    # 5. Créer le modèle
    model = ALSTM_PPO().to(device)

    # 6. Lancer PPO avec MLflow, DVC et checkpoints
    model = train_ppo(
        model,
        env,
        epochs=args.epochs,
        rollout_steps=args.rollout_steps,
        resume=args.resume,
        csv_path=args.csv,
        checkpoint_path=args.checkpoint,
        max_updates=args.max_updates
    )

    # 7. Sauvegarder les poids du modèle
    args.sortie.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with NamedTemporaryFile(
        dir=args.sortie.parent,
        suffix=".tmp",
        delete=False
    ) as fichier:
        chemin_temporaire = Path(fichier.name)

    try:
        torch.save({
            "model_state_dict": model.state_dict(),
            "portfolio_state": "gold_value",
            "debut_test": debut_test
        }, chemin_temporaire)

        chemin_temporaire.replace(args.sortie)

    finally:
        chemin_temporaire.unlink(missing_ok=True)

    print(f"Poids sauvegardés dans {args.sortie}.")


if __name__ == "__main__":
    main()
