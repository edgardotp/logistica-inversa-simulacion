from pathlib import Path
import pandas as pd, numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = str(Path(__file__).resolve().parent / "out")
C_ASIS, C_TOBE = "#eb6834", "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def ic(x):
    x = np.asarray(x); h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
    return x.mean(), h


# --- Fig. ablación
abl = pd.read_csv(f"{OUT}/ablacion.csv")
orden = ["AS-IS", "E1: Registro digital", "E3: Solo triaje IA", "E2: E1 + notificación automática", "TO-BE"]
etq = ["AS-IS (proceso actual)", "E1: registro digital", "E3: solo triaje IA", "E2: E1 + notificación automática", "TO-BE (modelo completo)"]
fig, ax = plt.subplots(figsize=(6.4, 2.9), dpi=220)
for i, e in enumerate(orden):
    m, h = ic(abl[abl.escenario == e].ciclo_medio)
    col = C_ASIS if e == "AS-IS" else (C_TOBE if e == "TO-BE" else "#86b6ef")
    ax.barh(i, m, height=0.6, color=col, xerr=h, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    ax.text(m + 0.12, i, f"{m:.2f} d", va="center", color=INK, fontsize=8)
ax.set_yticks(range(len(orden))); ax.set_yticklabels(etq, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("Tiempo medio de ciclo de devolución (días laborables)")
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(0, 8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_ablacion.png"); plt.close(fig)

# --- Fig. sensibilidad demanda (ciclo) + utilización por recurso
sd = pd.read_csv(f"{OUT}/sens_demanda.csv")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), dpi=220)
ax = axes[0]
for esc, col in [("AS-IS", C_ASIS), ("TO-BE", C_TOBE)]:
    ms, hs, xs = [], [], sorted(sd.demanda_dia.unique())
    for d in xs:
        m, h = ic(sd[(sd.escenario == esc) & (sd.demanda_dia == d)].ciclo_medio); ms.append(m); hs.append(h)
    ax.errorbar(xs, ms, yerr=hs, color=col, lw=2, marker="o", ms=5, capsize=3, label=esc)
    ax.text(xs[-1] + 0.4, ms[-1], esc, color=INK, fontsize=8, va="center")
ax.set_xticks(xs); ax.set_xticklabels(["20\n(base)", "24\n(+20 %)", "28\n(+40 %)"])
ax.set_xlabel("Demanda (devoluciones/día)"); ax.set_ylabel("Tiempo medio de ciclo (días)")
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_xlim(19, 30.5)
ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_title("(a) Tiempo de ciclo", fontsize=9, loc="left")
ax = axes[1]
rec = [("util_insp", "Inspección"), ("util_rep", "Reparación"), ("util_ope", "Reacond./reventa")]
w = 0.38
for k, (col_, nom) in enumerate(rec):
    for j, (esc, col) in enumerate([("AS-IS", C_ASIS), ("TO-BE", C_TOBE)]):
        v = sd[(sd.escenario == esc) & (sd.demanda_dia == 28)][col_].mean()
        ax.bar(k + (j - 0.5) * w, v, width=w - 0.04, color=col, label=esc if k == 0 else None)
        ax.text(k + (j - 0.5) * w, v + 1.5, f"{v:.0f}", ha="center", fontsize=7, color=INK)
ax.axhline(85, color=INK2, lw=0.8, ls="--"); ax.text(-0.55, 87, "85 %", fontsize=7, color=INK2, ha="left")
ax.set_xticks(range(3)); ax.set_xticklabels([r[1] for r in rec], fontsize=8)
ax.set_ylabel("Utilización (%)"); ax.set_ylim(0, 125)
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
ax.set_title("(b) Utilización de recursos con demanda +40 %", fontsize=9, loc="left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_sensibilidad_demanda.png"); plt.close(fig)

# --- Fig. sensibilidad precisión IA
sa = pd.read_csv(f"{OUT}/sens_precision.csv")
fig, ax = plt.subplots(figsize=(5.2, 2.9), dpi=220)
for dem, col, nom in [(20, C_TOBE, "Demanda base (20/día)"), (28, "#1c5cab", "Demanda +40 % (28/día)")]:
    xs = sorted(sa.precision_ia.unique()); ms = []; hs = []
    for a in xs:
        m, h = ic(sa[(sa.demanda_dia == dem) & (sa.precision_ia == a)].util_insp); ms.append(m); hs.append(h)
    ls = "-" if dem == 20 else "--"
    ax.errorbar([x * 100 for x in xs], ms, yerr=hs, color=col, ls=ls, lw=2, marker="o", ms=5, capsize=3, label=nom)
asis20 = sd[(sd.escenario == "AS-IS") & (sd.demanda_dia == 20)].util_insp.mean()
ax.axhline(asis20, color=C_ASIS, lw=1.2); ax.text(71, asis20 + 2, f"AS-IS, demanda base ({asis20:.0f} %)", fontsize=7, color=INK)
ax.set_xlabel("Exactitud del clasificador de triaje (%)"); ax.set_ylabel("Utilización de inspectores (%)")
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_sensibilidad_precision.png"); plt.close(fig)


# --- Diagramas
def caja(ax, x, y, w, h, txt, fc="#ffffff", ec=INK2, fs=7.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=INK, wrap=True,
            fontweight="bold" if bold else "normal")


def flecha(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1))


# Fig DSR
fig, ax = plt.subplots(figsize=(7.2, 2.4), dpi=220); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 3.2)
etapas = [("1. Identificación\ndel problema", "Diagnóstico del proceso\nde devoluciones y\nbrecha en la literatura"),
          ("2. Objetivos de\nla solución", "Requisitos y KPI:\nciclo, SLA, utilización,\nretrabajo"),
          ("3. Diseño y\ndesarrollo", "Arquitectura de 4 capas\ny clasificador de triaje"),
          ("4. Demostración", "Dataset sintético\ndeclarado y modelo SED\nAS-IS / TO-BE"),
          ("5. Evaluación", "Simulación Monte Carlo,\nablación, sensibilidad y\njuicio de expertos (V Aiken)")]
for i, (t, d) in enumerate(etapas):
    x = 0.1 + i * 2.0
    caja(ax, x, 1.75, 1.75, 1.0, t, fc="#cde2fb", bold=True)
    caja(ax, x - 0.05, 0.25, 1.85, 1.25, d, fs=5.7)
    if i < 4: flecha(ax, x + 1.75, 2.25, x + 2.0, 2.25)
ax.annotate("", xy=(4.95, 2.85), xytext=(8.95, 2.85),
            arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.8, connectionstyle="arc3,rad=0.25"))
ax.text(6.95, 3.12, "iteración (retroalimentación de expertos)", fontsize=6.5, color=INK2, ha="center")
fig.savefig(f"{OUT}/fig_dsr.png", bbox_inches="tight"); plt.close(fig)

# Fig arquitectura
fig, ax = plt.subplots(figsize=(7.0, 3.6), dpi=220); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.2)
capas = [("Capa 4\nAsistente conversacional\nde IA",
          ["Consultas en lenguaje\nnatural sobre casos y KPI", "Explicación de alertas\ny cuellos de botella", "Notificación automática\nal cliente"]),
         ("Capa 3\nBusiness Intelligence",
          ["Tablero de KPI: ciclo,\nSLA, retrabajo", "Utilización por recurso\ny alertas de saturación", "Reportes y\nexportación"]),
         ("Capa 2\nAnalítica e IA",
          ["Clasificador de triaje\n(destino de la devolución)", "Simulación SED\n(gemelo digital ligero)", "Regla de confirmación\nhumana del destino"]),
         ("Capa 1\nDatos",
          ["Registro digital de la\ndevolución (autoservicio)", "Historial de casos\ny productos", "Validación automática\nde datos"])]
for i, (t, items) in enumerate(capas):
    y = 3.9 - i * 1.25
    ax.add_patch(FancyBboxPatch((0.05, y - 0.05), 9.9, 1.1, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc=["#f0efec", "#e4eefb", "#cde2fb", "#f0efec"][i], ec=INK2, lw=0.8))
    ax.text(0.2, y + 0.5, t, fontsize=7, fontweight="bold", va="center", color=INK)
    for j, it in enumerate(items):
        caja(ax, 3.05 + j * 2.3, y + 0.08, 2.15, 0.85, it, fs=6.1)
fig.savefig(f"{OUT}/fig_arquitectura.png", bbox_inches="tight"); plt.close(fig)

# Fig AS-IS vs TO-BE
fig, ax = plt.subplots(figsize=(7.4, 3.0), dpi=220); ax.axis("off"); ax.set_xlim(0, 10.6); ax.set_ylim(0, 4)
asis = ["Registro manual\n(agente)", "Validación\ndocumental", "Recojo", "Inspección\ncompleta", "Aprobación diaria\nsupervisor", "Ejecución\ndel destino", "Notificación\nmanual"]
tobe = ["Registro digital\n+ validación auto.", "Triaje IA\n(predicción)", "Recojo", "Inspección de\nconfirmación", "Decisión\nautomática", "Ejecución\ndel destino", "Notificación\nautomática"]
ax.text(0.05, 3.75, "AS-IS", fontsize=8.5, fontweight="bold", color=C_ASIS)
ax.text(0.05, 1.75, "TO-BE", fontsize=8.5, fontweight="bold", color=C_TOBE)
for row, (lst, y, fc) in enumerate([(asis, 2.6, "#fbe3d8"), (tobe, 0.6, "#cde2fb")]):
    for i, t in enumerate(lst):
        x = 0.05 + i * 1.5
        caja(ax, x, y, 1.36, 0.95, t, fc=fc, fs=5.6)
        if i < len(lst) - 1: flecha(ax, x + 1.38, y + 0.475, x + 1.5, y + 0.475)
ax.annotate("", xy=(4.6, 3.55), xytext=(6.6, 3.55), arrowprops=dict(arrowstyle="-|>", color=C_ASIS, lw=0.9, connectionstyle="arc3,rad=0.4"))
ax.text(5.6, 3.95, "reinspección si el destino fue mal asignado", fontsize=6, color=INK2, ha="center")
ax.annotate("", xy=(4.6, 1.55), xytext=(5.05, 1.55), arrowprops=dict(arrowstyle="-|>", color=C_TOBE, lw=0.9, connectionstyle="arc3,rad=-1.4"))
ax.text(4.85, 1.95, "inspección completa si la predicción no se confirma", fontsize=6, color=INK2, ha="center")
fig.savefig(f"{OUT}/fig_asis_tobe.png", bbox_inches="tight"); plt.close(fig)
print("ok")
