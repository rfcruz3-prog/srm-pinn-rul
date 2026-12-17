"""
Loader para el dataset PRONOSTIA (FEMTO) de rodamientos.

Estructura esperada:
    <root>/
        Learning_set/
            Bearing1_1/acc_00001.csv, acc_00002.csv, ...
            Bearing1_2/
            ...
        Full_Test_Set/   (o Test_set/)
            Bearing1_3/
            ...

Cada acc_*.csv tiene 2560 filas (0.1 s de vibracion a 25.6 kHz) con 6 columnas:
    hora, minuto, segundo, microsegundo, accH (horizontal), accV (vertical)

Un snapshot cada 10 s.
"""
from __future__ import annotations
from pathlib import Path
from typing import Literal
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


SAMPLES_PER_FILE = 2560
SECONDS_BETWEEN_FILES = 10.0


def list_acc_files(bearing_dir: Path) -> list[Path]:
    """Devuelve los acc_*.csv ordenados por numero."""
    files = sorted(bearing_dir.glob("acc_*.csv"))
    if not files:
        raise FileNotFoundError(f"Sin acc_*.csv en {bearing_dir}")
    return files


def load_snapshot(path: Path, channel: Literal["H", "V", "both"] = "H",
                  downsample: int = 1) -> np.ndarray:
    """Lee un acc_*.csv y devuelve la aceleracion."""
    df = pd.read_csv(path, header=None,
                     names=["h", "m", "s", "us", "accH", "accV"])
    if channel == "H":
        sig = df["accH"].to_numpy(dtype=np.float32)
    elif channel == "V":
        sig = df["accV"].to_numpy(dtype=np.float32)
    else:  # both
        sig = df[["accH", "accV"]].to_numpy(dtype=np.float32)

    if downsample > 1:
        sig = sig[::downsample]
    return sig


def extract_features_per_snapshot(sig: np.ndarray) -> np.ndarray:
    """Features clasicas de dominio del tiempo (6) + FFT banda ancha (4)."""
    rms = np.sqrt(np.mean(sig ** 2))
    peak = np.max(np.abs(sig))
    kurtosis = (np.mean((sig - sig.mean()) ** 4) /
                (sig.std() ** 4 + 1e-12))
    skewness = (np.mean((sig - sig.mean()) ** 3) /
                (sig.std() ** 3 + 1e-12))
    crest = peak / (rms + 1e-12)
    shape = rms / (np.mean(np.abs(sig)) + 1e-12)

    # FFT en 4 bandas iguales
    spec = np.abs(np.fft.rfft(sig))
    bands = np.array_split(spec, 4)
    energies = np.array([float(np.mean(b ** 2)) for b in bands], dtype=np.float32)

    return np.concatenate([[rms, peak, kurtosis, skewness, crest, shape], energies]).astype(np.float32)


class PronostiaBearing(Dataset):
    """
    Un rodamiento completo (run-to-failure) como tensor de ventanas deslizantes.

    Cada muestra es una ventana de `window` snapshots consecutivos,
    con label el RUL normalizado del snapshot central.
    """
    def __init__(self, bearing_dir: str | Path, window: int = 10,
                 stride: int = 1, downsample: int = 10,
                 use_features: bool = True, channel: str = "H"):
        self.dir = Path(bearing_dir)
        self.window = window
        self.stride = stride
        self.downsample = downsample
        self.use_features = use_features
        self.channel = channel

        files = list_acc_files(self.dir)
        self.n_snapshots = len(files)

        # Precalcular el tensor completo por rodamiento (barato: pocos MB)
        if use_features:
            self.data = np.stack([
                extract_features_per_snapshot(load_snapshot(f, channel, 1))
                for f in files
            ])  # (N, F)
        else:
            self.data = np.stack([
                load_snapshot(f, channel, downsample) for f in files
            ])  # (N, L)

        # RUL normalizado: 1 al inicio, 0 al final
        total_life = self.n_snapshots * SECONDS_BETWEEN_FILES
        times = np.arange(self.n_snapshots) * SECONDS_BETWEEN_FILES
        self.rul = ((total_life - times) / total_life).astype(np.float32)
        self.total_life_s = total_life

        # Indices validos para ventanas completas
        self.indices = list(range(0, self.n_snapshots - window + 1, stride))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        start = self.indices[idx]
        end = start + self.window
        x = self.data[start:end]                # (window, F) o (window, L)
        y = self.rul[end - 1]                   # RUL al final de la ventana
        return x.astype(np.float32), np.float32(y)


def normalize_per_channel(trainsets: list[PronostiaBearing]):
    """Devuelve (mean, std) por canal calculadas sobre todos los rodamientos de entrenamiento."""
    all_data = np.concatenate([ds.data for ds in trainsets], axis=0)
    mu = all_data.mean(axis=0)
    sigma = all_data.std(axis=0) + 1e-8
    return mu.astype(np.float32), sigma.astype(np.float32)


def apply_normalization(datasets: list[PronostiaBearing], mu, sigma):
    for ds in datasets:
        ds.data = (ds.data - mu) / sigma


# Split estandar del PHM 2012 Challenge (condicion 1)
STANDARD_SPLIT_COND1 = {
    "train": ["Bearing1_1", "Bearing1_2"],
    "test":  ["Bearing1_3", "Bearing1_4", "Bearing1_5",
              "Bearing1_6", "Bearing1_7"],
}
