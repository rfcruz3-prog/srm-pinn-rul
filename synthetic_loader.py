
"""
Loader para el dataset sintetico.
Expone la interfaz de PronostiaBearing (torch Dataset).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset


def features_per_snapshot(snap_sig: np.ndarray) -> np.ndarray:
    """
    Convierte un snapshot crudo (L muestras, 5 canales =
    [i_a, i_b, i_c, i_d, omega]) en 13 features:

    - Por cada fase: RMS, pico, kurtosis (12)
    - Velocidad media (1)
    """

    feats = []

    for ch in range(4):
        x = snap_sig[:, ch]

        rms = float(np.sqrt(np.mean(x ** 2)))
        peak = float(np.max(np.abs(x)))

        if x.std() > 1e-9:
            kurt = float(
                np.mean((x - x.mean()) ** 4) /
                (x.std() ** 4 + 1e-12)
            )
        else:
            kurt = 3.0

        feats.extend([rms, peak, kurt])

    feats.append(float(snap_sig[:, 4].mean()))

    return np.array(feats, dtype=np.float32)


class SyntheticBearing(Dataset):
    """Un rodamiento sintetico expuesto como ventanas deslizantes."""

    def __init__(
        self,
        npz_path: str | Path,
        window: int = 16,
        stride: int = 1
    ):

        self.path = Path(npz_path)

        with np.load(self.path) as d:
            snaps = d["snaps"]
            self.rul = d["rul"].astype(np.float32)
            self.D = d["D"].astype(np.float32)

            self.meta = {
                "w_rpm": float(d["w_rpm"]),
                "Tl": float(d["Tl"]),
            }

        self.n_snapshots = len(self.rul)

        if len(snaps) != self.n_snapshots:
            raise ValueError(
                f"Datos inconsistentes en {self.path.name}: "
                f"{len(snaps)} snapshots y "
                f"{self.n_snapshots} etiquetas RUL."
            )

        if window < 1:
            raise ValueError("window debe ser mayor o igual a 1.")

        if stride < 1:
            raise ValueError("stride debe ser mayor o igual a 1.")

        self.data = np.stack(
            [features_per_snapshot(s) for s in snaps]
        ).astype(np.float32)

        self.window = window
        self.stride = stride

        # Solo ventanas completas
        if self.n_snapshots < self.window:
            self.indices = []
        else:
            self.indices = list(
                range(
                    0,
                    self.n_snapshots - self.window + 1,
                    self.stride
                )
            )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):

        start = self.indices[idx]
        end = start + self.window

        x = self.data[start:end]

        # RUL correspondiente al último instante de la ventana
        y = self.rul[end - 1]

        return (
            torch.from_numpy(x.copy()).float(),
            torch.tensor(y, dtype=torch.float32)
        )
