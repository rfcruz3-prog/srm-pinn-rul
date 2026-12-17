"""
Entrena la CNN-BiLSTM (benchmark) sobre el dataset sintetico o sobre PRONOSTIA.

Pensado para correr por celdas en Spyder:
    # %% config    -> edita rutas e hiperparametros
    # %% datos     -> carga y normaliza
    # %% modelo    -> construye la red
    # %% entrena   -> bucle de entrenamiento con barra de progreso
    # %% guarda    -> pesos y predicciones por rodamiento
    # %% figuras   -> curvas de aprendizaje y trayectorias predichas
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
# %% imports
import numpy as np
import torch
from pathlib import Path
from torch.utils.data import DataLoader, ConcatDataset
import matplotlib.pyplot as plt

from model import CNNBiLSTMRUL, rul_loss


# %% config
DATASET  = "synthetic"                  # "synthetic" | "pronostia"

# --- Si DATASET == "synthetic" ---
SYN_DIR        = Path("data/synthetic")
SYN_TRAIN_IDX  = list(range(1, 31))
SYN_TEST_IDX   = list(range(31, 41))

# --- Si DATASET == "plecs" ---
PLECS_DIR       = Path("runs/plecs")
PLECS_TRAIN_IDX = list(range(1, 16))
PLECS_TEST_IDX  = list(range(16, 21))

# --- Si DATASET == "pronostia" ---
PRONOSTIA_ROOT = Path("/ruta/a/FEMTO")

# --- Hiperparametros ---
WINDOW   = 10
EPOCHS   = 50
BATCH    = 64
LR       = 1e-3
SEED     = 42

OUT_DIR  = Path("runs/baseline")
OUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")


# %% datos
if DATASET == "synthetic":
    from synthetic_loader import SyntheticBearing
    train_sets = [SyntheticBearing(SYN_DIR / f"synthetic_bearing_{i:02d}.npz",
                                    window=WINDOW)
                  for i in SYN_TRAIN_IDX]
    test_sets  = [SyntheticBearing(SYN_DIR / f"synthetic_bearing_{i:02d}.npz",
                                    window=WINDOW)
                  for i in SYN_TEST_IDX]
    test_names = [f"bearing_{i:02d}" for i in SYN_TEST_IDX]
elif DATASET == "plecs":
    from plecs_loader import PlecsBearing
    train_sets = [PlecsBearing(PLECS_DIR / f"run_{i:02d}.mat", window=WINDOW) for i in PLECS_TRAIN_IDX]
    test_sets  = [PlecsBearing(PLECS_DIR / f"run_{i:02d}.mat", window=WINDOW) for i in PLECS_TEST_IDX]
    test_names = [f"run_{i:02d}" for i in PLECS_TEST_IDX]
else:
    from pronostia_loader import (PronostiaBearing, STANDARD_SPLIT_COND1,
                                   normalize_per_channel, apply_normalization)
    train_sets = [PronostiaBearing(PRONOSTIA_ROOT / "Learning_set" / n,
                                    window=WINDOW, use_features=True)
                  for n in STANDARD_SPLIT_COND1["train"]]
    test_sets  = [PronostiaBearing(PRONOSTIA_ROOT / "Full_Test_Set" / n,
                                    window=WINDOW, use_features=True)
                  for n in STANDARD_SPLIT_COND1["test"]]
    test_names = STANDARD_SPLIT_COND1["test"]

# Normalizacion por canal (estadisticas del train)
all_train = np.concatenate([ds.data for ds in train_sets], axis=0)
mu    = all_train.mean(axis=0).astype(np.float32)
sigma = (all_train.std(axis=0) + 1e-8).astype(np.float32)
for ds in train_sets + test_sets:
    ds.data = (ds.data - mu) / sigma
np.savez(OUT_DIR / "norm.npz", mu=mu, sigma=sigma)

train_loader = DataLoader(ConcatDataset(train_sets),
                          batch_size=BATCH, shuffle=True,
                          num_workers=0, pin_memory=True)

in_features = train_sets[0].data.shape[1]
print(f"in_features={in_features}  window={WINDOW}  train={len(train_sets)}  test={len(test_sets)}")


# %% modelo
model = CNNBiLSTMRUL(in_features=in_features, window=WINDOW).to(device)
opt   = torch.optim.Adam(model.parameters(), lr=LR)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
print(f"Parametros: {sum(p.numel() for p in model.parameters()):,}")


# %% entrena
history = {"train_mse": [], "test_rmse": []}
for epoch in range(1, EPOCHS + 1):
    model.train()
    losses = []
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        pred = model(xb)
        loss = rul_loss(pred, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    sched.step()

    model.eval()
    errs = []
    with torch.no_grad():
        for ds in test_sets:
            dl = DataLoader(ds, batch_size=BATCH, shuffle=False)
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                errs.append(((pred["rul"] - yb) ** 2).cpu().numpy())
    rmse = float(np.sqrt(np.concatenate(errs).mean()))
    history["train_mse"].append(float(np.mean(losses)))
    history["test_rmse"].append(rmse)
    print(f"ep {epoch:3d}  train_mse {np.mean(losses):.4f}  test_rmse {rmse:.4f}  "
          f"lr {sched.get_last_lr()[0]:.2e}")
        


# %% guarda
torch.save(model.state_dict(), OUT_DIR / "weights.pt")


preds_by_bearing = {}
model.eval()

with torch.no_grad():

    for name, ds in zip(test_names, test_sets):

        # Ignorar rodamientos sin ventanas completas
        if len(ds) == 0:
            print(f"{name}: omitido (menos de {WINDOW} snapshots)")
            continue

        dl = DataLoader(
            ds,
            batch_size=BATCH,
            shuffle=False
        )

        ys, ps = [], []

        for xb, yb in dl:

            xb = xb.to(device)

            pred = model(xb)["rul"]

            ps.append(pred.cpu().numpy())
            ys.append(yb.numpy())

        preds_by_bearing[name] = {
            "y_true": np.concatenate(ys),
            "y_pred": np.concatenate(ps)
        }

# Guardar predicciones
if len(preds_by_bearing) > 0:

    np.savez(
        OUT_DIR / "preds.npz",
        **{
            f"{k}__{sub}": v[sub]
            for k, v in preds_by_bearing.items()
            for sub in ("y_true", "y_pred")
        }
    )

    print("\nPredicciones guardadas correctamente.")

else:
    print("\nNo existen rodamientos de prueba con ventanas completas.")

print(f"Rodamientos evaluados: {len(preds_by_bearing)}")


np.savez(OUT_DIR / "preds.npz", **{
    f"{k}__{sub}": v[sub]
    for k, v in preds_by_bearing.items() for sub in ("y_true", "y_pred")
})
print(f"\nGuardado en {OUT_DIR}")


# %% figuras
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(history["train_mse"], label="train MSE")
axes[0].plot(history["test_rmse"], label="test RMSE")
axes[0].set_xlabel("epoca"); axes[0].legend()
axes[0].set_title("Curva de aprendizaje")
axes[0].grid(alpha=0.3)

cmap = plt.get_cmap("tab10")
for i, (name, pb) in enumerate(preds_by_bearing.items()):
    axes[1].plot(pb["y_true"], "--", color=cmap(i), alpha=0.35)
    axes[1].plot(pb["y_pred"], color=cmap(i), alpha=0.9, label=name)
axes[1].set_xlabel("ventana"); axes[1].set_ylabel("RUL normalizado")
axes[1].set_title("Predicciones (solido) vs real (punteado)")
axes[1].set_ylim(-0.05, 1.1)
axes[1].legend(fontsize=8, ncol=2)
axes[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
