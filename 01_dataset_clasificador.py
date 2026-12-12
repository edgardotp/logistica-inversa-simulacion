"""
ETP25 - Módulo de triaje inteligente (componente IA del modelo).
Genera un dataset SINTÉTICO de devoluciones de electrodomésticos a partir de
reglas documentadas + ruido, entrena un clasificador de destino de la devolución
(reparación, reacondicionamiento, reventa, reciclaje) y reporta métricas.
El dataset es sintético y así debe declararse en el artículo.
"""
import json
from pathlib import Path
OUT = str(Path(__file__).resolve().parent / "out")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 2026
rng = np.random.default_rng(SEED)
N = 6000

categorias = ["Refrigeradora", "Lavadora", "Cocina", "Microondas", "Televisor", "Pequeño electrodoméstico"]
p_cat = [0.18, 0.20, 0.12, 0.15, 0.20, 0.15]
precio_base = {"Refrigeradora": 2800, "Lavadora": 2200, "Cocina": 1500,
               "Microondas": 450, "Televisor": 2000, "Pequeño electrodoméstico": 250}
motivos = ["Falla funcional", "Daño estético", "Arrepentimiento", "Error de despacho", "Daño en transporte"]
p_mot = [0.40, 0.15, 0.20, 0.10, 0.15]
canales = ["Tienda", "Web", "Call center"]

df = pd.DataFrame({
    "categoria": rng.choice(categorias, N, p=p_cat),
    "motivo": rng.choice(motivos, N, p=p_mot),
    "canal": rng.choice(canales, N, p=[0.45, 0.35, 0.20]),
    "antiguedad_dias": np.round(rng.gamma(2.0, 60, N)).astype(int),
    "empaque_original": rng.random(N) < 0.55,
    "uso_reportado": rng.choice(["Sin uso", "Uso leve", "Uso intensivo"], N, p=[0.30, 0.45, 0.25]),
    "severidad_falla": rng.integers(0, 4, N),  # 0 = sin falla ... 3 = falla grave
})
df["precio"] = df["categoria"].map(precio_base) * rng.lognormal(0, 0.25, N)
df["garantia_vigente"] = df["antiguedad_dias"] <= 365
df.loc[df["motivo"].isin(["Arrepentimiento", "Error de despacho"]), "severidad_falla"] = 0


def regla_destino(r):
    """Reglas de negocio documentadas (base de etiquetado)."""
    if r.motivo in ("Arrepentimiento", "Error de despacho"):
        if r.empaque_original and r.uso_reportado == "Sin uso":
            return "Reventa"
        return "Reacondicionamiento"
    if r.motivo == "Daño estético":
        return "Reacondicionamiento" if r.precio > 400 else "Reciclaje"
    if r.motivo == "Daño en transporte":
        if r.severidad_falla >= 3 and r.precio < 800:
            return "Reciclaje"
        return "Reparación" if r.severidad_falla >= 2 else "Reacondicionamiento"
    # Falla funcional
    if r.severidad_falla == 3 and (r.precio < 600 or r.antiguedad_dias > 540):
        return "Reciclaje"
    if r.severidad_falla >= 1:
        return "Reparación"
    return "Reacondicionamiento"


df["destino"] = df.apply(regla_destino, axis=1)
# Ruido de etiqueta (10 %): decisiones humanas inconsistentes / información incompleta
clases = ["Reparación", "Reacondicionamiento", "Reventa", "Reciclaje"]
mask = rng.random(N) < 0.10
df.loc[mask, "destino"] = rng.choice(clases, mask.sum())
# Ruido de captura: la severidad reportada por el cliente no siempre coincide con la real
noise = rng.random(N) < 0.15
df.loc[noise, "severidad_falla"] = rng.integers(0, 4, noise.sum())

X = df.drop(columns=["destino"])
y = df["destino"]
cat_cols = ["categoria", "motivo", "canal", "uso_reportado"]
num_cols = ["antiguedad_dias", "precio", "severidad_falla"]
bool_cols = ["empaque_original", "garantia_vigente"]
X[bool_cols] = X[bool_cols].astype(int)

pre = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", StandardScaler(), num_cols + bool_cols),
])

modelos = {
    "Regresión logística": LogisticRegression(max_iter=2000),
    "Árbol de decisión": DecisionTreeClassifier(max_depth=6, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
}

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
res = []
fitted = {}
for nombre, m in modelos.items():
    pipe = Pipeline([("pre", pre), ("clf", m)])
    cv = cross_val_score(pipe, X_tr, y_tr, cv=skf, scoring="f1_macro")
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_te)
    res.append({"modelo": nombre,
                "f1_macro_cv_media": cv.mean(), "f1_macro_cv_de": cv.std(ddof=1),
                "accuracy_test": accuracy_score(y_te, pred),
                "f1_macro_test": f1_score(y_te, pred, average="macro")})
    fitted[nombre] = (pipe, pred)

res_df = pd.DataFrame(res)
mejor = res_df.sort_values("f1_macro_test", ascending=False).iloc[0]["modelo"]
pipe, pred = fitted[mejor]
rep = classification_report(y_te, pred, labels=clases, output_dict=True, zero_division=0)
cm = confusion_matrix(y_te, pred, labels=clases)

# Importancia de variables (Random Forest)
rf_pipe = fitted["Random Forest"][0]
names = rf_pipe.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=names).sort_values(ascending=False)

out = OUT
import os
os.makedirs(out, exist_ok=True)
df.to_csv(f"{out}/dataset_sintetico_devoluciones.csv", index=False, encoding="utf-8-sig")
res_df.to_csv(f"{out}/tabla_modelos.csv", index=False)
pd.DataFrame(rep).T.to_csv(f"{out}/reporte_clasificacion.csv")
pd.DataFrame(cm, index=clases, columns=clases).to_csv(f"{out}/matriz_confusion.csv")
imp.head(10).to_csv(f"{out}/importancia_variables.csv")

# Figura matriz de confusión
fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=200)
cmn = cm / cm.sum(axis=1, keepdims=True)
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(4)); ax.set_xticklabels(clases, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(clases, fontsize=8)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm[i,j]}\n({cmn[i,j]:.0%})", ha="center", va="center", fontsize=7,
                color="white" if cmn[i, j] > 0.5 else "black")
ax.set_xlabel("Destino predicho", fontsize=9); ax.set_ylabel("Destino real", fontsize=9)
ax.set_title("Matriz de confusión – bosque aleatorio (conjunto de prueba)", fontsize=9)
fig.colorbar(im, fraction=0.046, pad=0.04)
fig.tight_layout(); fig.savefig(f"{out}/fig_matriz_confusion.png"); plt.close(fig)

resumen = {"N": N, "distribucion_clases": y.value_counts().to_dict(), "mejor_modelo": mejor,
           "accuracy_mejor": float(res_df.set_index("modelo").loc[mejor, "accuracy_test"]),
           "f1_mejor": float(res_df.set_index("modelo").loc[mejor, "f1_macro_test"])}
json.dump(resumen, open(f"{out}/resumen_clasificador.json", "w"), ensure_ascii=False, indent=2)
print(res_df.round(3).to_string(index=False))
print(json.dumps(resumen, ensure_ascii=False, indent=2))
print(pd.DataFrame(rep).T.round(3))
print(imp.head(8).round(3))
