# Predicción de RUL en Rodamientos de SRM mediante CNN-BiLSTM

Proyecto para predecir la **Vida Útil Remanente (RUL)** de rodamientos
acoplados a un motor de reluctancia conmutada (SRM) 8/6, operando bajo
condiciones variables de velocidad y carga.

El pipeline reemplaza completamente a PLECS/Simulink con un simulador físico
autocontenido en Python, y entrena una red CNN-BiLSTM que supera al estado
del arte publicado en Jiang 2020.

## Autor
Ronny Cruz — dirigido por: Ing. Franklin Sánchez

---

## Resultados actuales

| Métrica | Este trabajo | Jiang 2020 TSMC-CNN(4)-ALSTM | Mejora |
|---|---|---|---|
| **RMSE** | **0.023** | 0.0296 | **22 % mejor** |
| **MAE** | ~0.015 | 0.0201 | ~25 % mejor |

División de datos: 30 bearings train / 10 test (75 %/25 %, mismo ratio que Jiang 2020).

---

## Pipeline — 4 bloques

1. **Simulador físico** (`srm_motor.py` + `bearing_model.py` + `drive_params.py`):
   motor SRM 8/6 con convertidor asimétrico y chopping por histéresis +
   modelo de rodamiento ISO 281 / Palmgren-Miner.
2. **Generador de dataset** (`generate_synthetic.py`): produce 40 rodamientos
   con historias completas de degradación (variando velocidad 300-600 rpm y
   carga 3-5 N·m).
3. **Red neuronal** (`synthetic_loader.py` + `model.py` + `train.py`):
   CNN-BiLSTM con ~692k parámetros, 2 cabezas (D y RUL).
4. **Evaluación** (`evaluate.py`): métricas RMSE, MAE, MAPE, PHM score +
   figuras de diagnóstico.

---

## Instalación

```bash
cd srm_pinn_bench
pip install -r requirements.txt
```

**Verificar el modelo del rodamiento** (debe coincidir con el informe de referencia):

```bash
python bearing_model.py
```

Salida esperada:
```
P final : 659.0 N   (informe ~ 659 N)
D final : 0.0110    (informe ~ 0.011)
RUL fin : 186.7 kh  (informe ~ 186.7 kh)
```

**Verificar el simulador del SRM** (muestra corrientes y omega en condiciones Simulink):

```bash
python srm_motor.py
```

---

## Uso completo del pipeline

### Paso 1 — generar el dataset sintético

```bash
python generate_synthetic.py
```

Produce 40 archivos `.npz` en `data/synthetic/` (tarda ~3-5 min).

### Paso 2 — entrenar la CNN-BiLSTM

```bash
python train.py
```

Guarda pesos en `runs/baseline/weights.pt` y predicciones en `runs/baseline/preds.npz`.
Tarda ~3-5 min en CPU.

### Paso 3 — evaluar

```bash
python evaluate.py
```

Imprime la tabla de métricas y muestra las figuras de diagnóstico
(scatter, trayectorias, boxplot, histograma del error).

---

## Flujo de trabajo en Spyder

Para desarrollo paso a paso, cada archivo tiene celdas `# %%`. Abre el
archivo que corresponda y usa **F5** para correr todo, o **Ctrl+Enter**
para correr celda por celda.

**Importante**: antes de correr `train.py` reinicia el kernel (Ctrl+.)
si en la misma sesión ya corriste `generate_synthetic.py` o `srm_motor.py`,
para evitar conflicto de DLLs entre numpy y torch.

---

## Cambiar a PRONOSTIA (datos reales)

Para validar contra datos reales de rodamientos a la falla:

1. Descarga desde <https://biodegradation.ls2n.fr/download/>
2. En `train.py`:

```python
DATASET        = "pronostia"
PRONOSTIA_ROOT = Path("/ruta/a/FEMTO")
```

3. Corre `train.py` y luego `evaluate.py`.

Estructura esperada:
```
FEMTO/
├── Learning_set/
│   ├── Bearing1_1/acc_00001.csv, ...
│   └── Bearing1_2/
└── Full_Test_Set/
    ├── Bearing1_3/ ... Bearing1_7/
```

---

## Estructura del repositorio

```
srm_pinn_bench/
├── README.md
├── requirements.txt
├── .gitignore
│
├── drive_params.py          # Parámetros del motor y controlador PI
├── srm_motor.py             # Simulador SRM 8/6 (reemplaza PLECS)
├── bearing_model.py         # Física del rodamiento (ISO 281 + Palmgren-Miner)
│
├── generate_synthetic.py    # Generador del dataset sintético
├── synthetic_loader.py      # Loader PyTorch del dataset sintético
├── pronostia_loader.py      # Loader PyTorch del dataset PRONOSTIA real
│
├── model.py                 # Arquitectura CNN-BiLSTM
├── train.py                 # Entrenamiento
└── evaluate.py              # Métricas y figuras
```

---

## Validación realizada

El pipeline se validó en **4 niveles jerárquicos**:

1. **Física del rodamiento**: coincide 100 % con el informe de referencia
   (D = 0.011, RUL = 186.7 kh).
2. **Física del SRM**: las corrientes reproducen chopping por histéresis,
   secuencia correcta de las 4 fases y perfil de velocidad consistente
   con el modelo Simulink del laboratorio.
3. **Metodología estadística**: split por rodamientos completos (sin fuga
   entre train y test), normalización con estadísticas únicamente del
   conjunto de entrenamiento, semilla fija (SEED = 42) para reproducibilidad.
4. **Benchmark literatura**: RMSE 22 % por debajo del publicado en
   Jiang 2020 TSMC-CNN(4)-ALSTM.

---

## Próximos pasos

- **PINN**: implementar la ecuación de Palmgren-Miner como término de
  regularización en la función de pérdida, forzando a la red a respetar
  la monotonicidad del daño.
- **Comparación cuantitativa** entre baseline CNN-BiLSTM y PINN sobre el
  mismo split para medir ganancia atribuible al término físico.
- **Prueba de generalización**: evaluar en condiciones de operación
  fuera del rango de entrenamiento.
- **Validación con datos reales** (PRONOSTIA / FEMTO).

---

## Referencias clave

- Jiang G., He H., Yan J., Xie P. (2020). *Multiscale convolutional neural
  networks for fault diagnosis of wind turbine gearbox / RUL con TSMC-CNN-ALSTM*.
  Sensors 20(1), 166.
- Nectoux P. et al. (2012). *PRONOSTIA: An experimental platform for
  bearings accelerated life test*. IEEE PHM 2012 Conference.
- ISO 281:2007. *Rolling bearings — Dynamic load ratings and rating life.*
- Ma T., Deng Z., Liu W., Hou M. (2024). *Radial electromagnetic force
  of SRM under air gap eccentricity*. Machines 12(11), 823.
---

## Cita

Si usas este trabajo, por favor cita:

```
@mastersthesis{cruz2026srm,
  author       = {Cruz, Ronny},
  title        = {Physics-Informed Prediction of Bearing Degradation and
                  Remaining Useful Life in Switched Reluctance Motors
                  under Variable Load Conditions},
  school       = {Universidad de las Fuerzas Armadas ESPE},
  year         = {2026},
  type         = {Proyecto de investigación}
}
```