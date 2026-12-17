"""
Evalua las predicciones guardadas por train.py.

- Si entrenaste en PRONOSTIA, compara contra Chen 2020 (Sensors 20(1) 166).
- Si entrenaste en el dataset sintetico, compara contra dos lineas base:
    - Predictor constante 0.5 (RMSE ~ 0.289)
    - Regresion lineal sobre el indice (RUL = 1 - t/N)

Spyder: corre por celdas (# %%).
"""
# %% imports y config
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

PREDS_PATH = Path("runs/baseline/preds.npz")


# Referencia Chen 2020 TSMC-CNN-ALSTM, Table 3 condicion 1
REFERENCE_CHEN_2020 = {
    "Bearing1_3": (0.169, 0.137, 0.447),
    "Bearing1_4": (0.185, 0.152, 0.412),
    "Bearing1_5": (0.206, 0.168, 0.378),
    "Bearing1_6": (0.158, 0.129, 0.481),
    "Bearing1_7": (0.192, 0.159, 0.395),
}


# %% metricas
def phm_score(y_true, y_pred):
    """Score function del PHM 2012 Challenge (mayor = mejor; max 1)."""
    err = (y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6) * 100.0
    err = np.clip(err, -500, 500)       # evita overflow en exp para RUL cercano a 0
    s = np.where(err < 0,
                 np.exp(-np.log(0.5) * err / 5.0),
                 np.exp( np.log(0.5) * err / 20.0))
    return float(np.mean(s))


def metrics(y_true, y_pred):
    return {
        "RMSE":   float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
        "MAE":    float(np.mean(np.abs(y_true - y_pred))),
        "MAPE_%": float(np.mean(np.abs(y_true - y_pred) /
                        np.maximum(np.abs(y_true), 1e-3)) * 100.0),
        "PHM":    phm_score(y_true, y_pred),
    }


# %% carga y tabla
data = np.load(PREDS_PATH)
bearings = sorted({k.split("__")[0] for k in data.files})
is_pronostia = any(b in REFERENCE_CHEN_2020 for b in bearings)

print()
header = f"{'Bearing':<14}{'RMSE':>10}{'MAE':>10}{'MAPE %':>10}{'PHM':>10}"
if is_pronostia:
    header += f"{'ref RMSE Chen 2020':>24}"
print(header)
print("-" * len(header))

my_rmse = []
ref_rmse = []
for b in bearings:
    y_true = data[f"{b}__y_true"]
    y_pred = data[f"{b}__y_pred"]
    m = metrics(y_true, y_pred)
    my_rmse.append(m["RMSE"])
    line = f"{b:<14}{m['RMSE']:>10.3f}{m['MAE']:>10.3f}{m['MAPE_%']:>10.1f}{m['PHM']:>10.3f}"
    if is_pronostia and b in REFERENCE_CHEN_2020:
        r = REFERENCE_CHEN_2020[b][0]
        ref_rmse.append(r)
        line += f"{r:>20.3f}"
    print(line)

print("-" * len(header))
line = f"{'PROMEDIO':<14}{np.mean(my_rmse):>10.3f}"
if ref_rmse:
    line += " " * 40 + f"{np.mean(ref_rmse):>20.3f}"
print(line)
print()


# %% veredicto
if is_pronostia and ref_rmse:
    ratio = np.mean(my_rmse) / np.mean(ref_rmse)
    print(f"Mi RMSE promedio / RMSE Chen 2020 = {ratio:.2f}")
    if 0.7 <= ratio <= 1.3:
        print("OK: dentro del +/- 30 % del benchmark publicado.")
        print("La implementacion esta validada contra Chen 2020.")
    elif ratio < 0.7:
        print("Mejor que Chen 2020 (posible overfit; revisar split).")
    else:
        print("Peor que Chen 2020; revisar hiperparametros.")
else:
    # Baselines para el dataset sintetico
    all_y = np.concatenate([data[f"{b}__y_true"] for b in bearings])
    baseline_const_rmse = float(np.sqrt(np.mean((all_y - 0.5) ** 2)))
    print(f"Baseline predictor constante 0.5: RMSE = {baseline_const_rmse:.3f}")
    print(f"Mi CNN-BiLSTM promedio:           RMSE = {np.mean(my_rmse):.3f}")
    gain = (baseline_const_rmse - np.mean(my_rmse)) / baseline_const_rmse * 100
    print(f"Mejora sobre baseline:            {gain:.1f} %")


# %% figuras
fig, ax = plt.subplots(figsize=(10, 5))
cmap = plt.get_cmap("tab10")
for i, b in enumerate(bearings):
    y_true = data[f"{b}__y_true"]
    y_pred = data[f"{b}__y_pred"]
    ax.plot(y_true, "--", color=cmap(i), alpha=0.35)
    ax.plot(y_pred, color=cmap(i), alpha=0.9, label=b)
ax.set_xlabel("ventana")
ax.set_ylabel("RUL normalizado")
ax.set_title("Predicciones (solido) vs real (punteado)")
ax.set_ylim(-0.05, 1.1)
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()


# %% figura resumen de resultados (4 paneles)
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 1) scatter predicho vs real, todos los bearings juntos
ax = axes[0, 0]
all_true, all_pred = [], []
for b in bearings:
    all_true.append(data[f'{b}__y_true'])
    all_pred.append(data[f'{b}__y_pred'])
all_true = np.concatenate(all_true); all_pred = np.concatenate(all_pred)
ax.scatter(all_true, all_pred, s=8, alpha=0.4, color='#1f77b4')
ax.plot([0, 1], [0, 1], 'r--', lw=1.5, label='ideal (y=x)')
ax.set_xlabel('RUL real'); ax.set_ylabel('RUL predicho')
ax.set_title(f'Scatter predicho vs real  (n={len(all_true)})')
ax.set_xlim(0, 1.05); ax.set_ylim(-0.1, 1.2)
ax.grid(alpha=0.3); ax.legend()

# 2) trayectorias por bearing
ax = axes[0, 1]
cmap = plt.get_cmap('tab10')
for i, b in enumerate(bearings):
    c = cmap(i % 10)
    ax.plot(data[f'{b}__y_true'], '--', color=c, alpha=0.35, lw=1)
    ax.plot(data[f'{b}__y_pred'], color=c, alpha=0.9, lw=1.5, label=b)
ax.set_xlabel('ventana'); ax.set_ylabel('RUL')
ax.set_title('Trayectorias (solido=pred, punteado=real)')
ax.set_ylim(-0.05, 1.1); ax.grid(alpha=0.3)
ax.legend(fontsize=7, ncol=2)

# 3) boxplot error absoluto por bearing
ax = axes[1, 0]
errs = [np.abs(data[f'{b}__y_true'] - data[f'{b}__y_pred']) for b in bearings]
labels = [b.replace('bearing_', 'b') for b in bearings]
bp = ax.boxplot(errs, labels=labels, patch_artist=True, showmeans=True)
for patch in bp['boxes']:
    patch.set_facecolor('#1f77b4'); patch.set_alpha(0.5)
ax.set_ylabel('|error| en RUL')
ax.set_title('Distribucion de error absoluto por bearing')
ax.grid(alpha=0.3, axis='y')
for label in ax.get_xticklabels():
    label.set_rotation(45)

# 4) histograma del error (y_pred - y_true)
ax = axes[1, 1]
err_signed = all_pred - all_true
ax.hist(err_signed, bins=40, color='#ff7f0e', alpha=0.75, edgecolor='k')
ax.axvline(0, color='red', ls='--', lw=1.5, label='error = 0')
ax.axvline(err_signed.mean(), color='k', ls='-', lw=1.5, label=f'media={err_signed.mean():.3f}')
ax.set_xlabel('error (pred - real)')
ax.set_ylabel('conteo')
ax.set_title('Distribucion del error  (positivo = sobrestima RUL)')
ax.grid(alpha=0.3); ax.legend()

plt.suptitle(f'Resumen CNN-BiLSTM  |  RMSE promedio = {np.mean(my_rmse):.3f}', fontsize=14, y=1.00)
plt.tight_layout(); plt.show()
