
import torch
import torch.nn as nn


# ============================================================
# 1. ARCHITECTURE DEEPSETS
# ============================================================

class DeepSetsPositions(nn.Module):

    def __init__(self):
        super().__init__()

        # Chaque position contient 2 valeurs :
        # 1. Valeur actuelle en dollars
        # 2. Prix d'achat

        self.phi = nn.Sequential(
            nn.Linear(2, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU()
        )

        # Réseau après l'agrégation
        self.rho = nn.Sequential(
            nn.Linear(64, 64),
            nn.GELU(),
            nn.Linear(64, 64)
        )

    # ========================================================
    # 2. FORWARD
    # ========================================================

    def forward(self, positions, mask):

        # positions : (batch, N, 2)
        # mask : (batch, N)
        #
        # N = nombre maximal de positions représentées
        # mask = True pour une position réelle
        # mask = False pour un emplacement vide

        if positions.ndim != 3 or positions.shape[-1] != 2:
            raise ValueError(
                "positions doit avoir la forme (batch, N, 2)"
            )

        if mask.shape != positions.shape[:2]:
            raise ValueError(
                "mask doit avoir la forme (batch, N)"
            )

        if mask.dtype != torch.bool:
            raise ValueError(
                "mask doit être de type bool"
            )

        # ----------------------------------------------------
        # A. Encoder chaque position
        # ----------------------------------------------------

        h = self.phi(positions)

        # h : (batch, N, 64)

        # ----------------------------------------------------
        # B. Ignorer les positions vides
        # ----------------------------------------------------

        h = h * mask.unsqueeze(-1).to(h.dtype)

        # ----------------------------------------------------
        # C. Agrégation par somme
        # ----------------------------------------------------

        h = h.sum(dim=1)

        # h : (batch, 64)

        # ----------------------------------------------------
        # D. Réseau Rho
        # ----------------------------------------------------

        h_positions = self.rho(h)

        # h_positions : (batch, 64)

        # Si aucune position n'est ouverte,
        # retourner exactement un vecteur nul.

        a_des_positions = mask.any(
            dim=1, keepdim=True
        )

        h_positions = torch.where(
            a_des_positions,
            h_positions,
            torch.zeros_like(h_positions)
        )

        return h_positions


# ============================================================
# 3. TEST
# ============================================================

if __name__ == "__main__":

    model = DeepSetsPositions()
    model.eval()

    # Deux exemples de portefeuilles
    # Trois emplacements possibles par portefeuille

    positions = torch.tensor(
        [
            # Portefeuille 1 : 2 positions ouvertes
            [
                [500.0, 4200.0],
                [300.0, 4230.0],
                [0.0, 0.0]
            ],

            # Portefeuille 2 : aucune position
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0]
            ]
        ],
        dtype=torch.float32
    )

    # True = position existante
    # False = emplacement vide

    mask = torch.tensor(
        [
            [True, True, False],
            [False, False, False]
        ],
        dtype=torch.bool
    )

    with torch.no_grad():
        h_positions = model(positions, mask)

    print("\n=== TEST DEEPSETS ===")

    print("Positions :", positions.shape)
    print("Mask :", mask.shape)
    print("H_positions :", h_positions.shape)

    print("\nPortefeuille 1 :")
    print(h_positions[0, :5])

    print("\nPortefeuille 2 (vide) :")
    print(h_positions[1, :5])

    assert h_positions.shape == (2, 64)

    assert torch.all(h_positions[1] == 0)

    # Vérifier que changer l'ordre des positions
    # ne change pas la représentation finale.

    positions_inversees = positions[:, [1, 0, 2], :]
    mask_inverse = mask[:, [1, 0, 2]]

    with torch.no_grad():
        h_inverse = model(
            positions_inversees,
            mask_inverse
        )

    assert torch.allclose(
        h_positions,
        h_inverse,
        atol=1e-4,
        rtol=1e-5
    )

    print("\nDEEPSETS : OK")
