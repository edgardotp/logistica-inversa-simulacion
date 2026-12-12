from pathlib import Path
"""
ETP25 - Simulación de eventos discretos (SED) del proceso de logística inversa.
Escenario AS-IS (proceso manual) vs TO-BE (modelo propuesto: registro digital,
triaje con IA, decisión automática, BI y notificación automática).
Unidad de tiempo: minutos laborables (jornada = 480 min).
Todos los parámetros son supuestos de escenario base declarados en la Tabla de
parámetros del artículo y se someten a análisis de sensibilidad y a validación
de plausibilidad por juicio de expertos.
"""
import json, os
import numpy as np
import pandas as pd
import simpy
from scipy import stats

DIA = 480.0
OUT = str(Path(__file__).resolve().parent / "out")
os.makedirs(OUT, exist_ok=True)
ACC_IA = json.load(open(f"{OUT}/resumen_clasificador.json"))["accuracy_mejor"]

BASE = dict(
    demanda_dia=20,                 # devoluciones por día (Poisson)
    mix={"Reparación": 0.32, "Reacondicionamiento": 0.52, "Reventa": 0.07, "Reciclaje": 0.09},
    n_agentes=2, n_inspectores=5, n_reparadores=5, n_operarios=4,
    # AS-IS
    reg_manual=(10, 20, 35),             # min, triangular
    valid_doc_dias=(0.5, 1.0, 3.0),      # días, espera de validación documental
    p_incompleto_asis=0.30, recontacto_dias=1.0,
    insp_completa=(40, 75, 130),         # min
    hora_aprobacion=420,                 # aprobación de supervisor 1 vez/día (min 420)
    p_error_manual=0.12,                 # destino mal asignado -> reinspección
    notif_manual_dias=(0.5, 1.0, 2.0),
    # Común
    recojo_dias=(1.0, 2.0, 4.0),
    reparacion=(120, 240, 480), reacond=(60, 120, 200), reventa=(15, 30, 45),
    reciclaje_dias=(0.5, 1.0, 2.0),
    # TO-BE
    reg_digital_dias=0.1, p_incompleto_tobe=0.10, asistente_dias=0.25,
    insp_confirmacion=(20, 35, 60),
    precision_ia=ACC_IA,
    notif_auto_dias=0.05,
    sla_dias=7.0,
)


def tri(rng, a):
    return rng.triangular(a[0], a[1], a[2])


ESCENARIOS = {
    "AS-IS": set(),
    "TO-BE": {"registro", "triaje", "notif"},
    "E1: Registro digital": {"registro"},
    "E2: E1 + notificación automática": {"registro", "notif"},
    "E3: Solo triaje IA": {"triaje"},
}


def correr(escenario, p, semilla, horizonte_dias=90, warmup_dias=20):
    comp = ESCENARIOS[escenario]
    rng = np.random.default_rng(semilla)
    env = simpy.Environment()
    R = {k: simpy.Resource(env, capacity=p[f"n_{k}"]) for k in ["agentes", "inspectores", "reparadores", "operarios"]}
    casos = []
    ocupado = {"inspectores": 0.0, "reparadores": 0.0, "operarios": 0.0}
    destinos = list(p["mix"].keys()); probs = list(p["mix"].values())

    def usar(res, dur, clave=None):
        with R[res].request() as req:
            t0 = env.now
            yield req
            espera = env.now - t0
            yield env.timeout(dur)
            if clave and env.now > warmup_dias * DIA:
                ocupado[clave] += dur
            return espera

    def caso(i):
        c = {"id": i, "llegada": env.now, "retrabajo": 0, "espera_insp": 0.0}
        destino = rng.choice(destinos, p=probs)
        # 1) Registro y validación
        if "registro" in comp:
            yield env.timeout(p["reg_digital_dias"] * DIA)
            if rng.random() < p["p_incompleto_tobe"]:
                yield env.timeout(p["asistente_dias"] * DIA)
        else:
            yield from usar("agentes", tri(rng, p["reg_manual"]))
            yield env.timeout(tri(rng, p["valid_doc_dias"]) * DIA)
            if rng.random() < p["p_incompleto_asis"]:
                yield env.timeout(p["recontacto_dias"] * DIA)
        # 2) Recojo
        yield env.timeout(tri(rng, p["recojo_dias"]) * DIA)
        # 3) Inspección y decisión de destino
        if "triaje" in comp:
            acierta = rng.random() < p["precision_ia"]
            e = yield from usar("inspectores", tri(rng, p["insp_confirmacion"]), "inspectores")
            c["espera_insp"] += e
            if not acierta:  # discrepancia detectada en la confirmación -> inspección completa
                c["retrabajo"] += 1
                e = yield from usar("inspectores", tri(rng, p["insp_completa"]), "inspectores")
                c["espera_insp"] += e
        else:
            while True:
                e = yield from usar("inspectores", tri(rng, p["insp_completa"]), "inspectores")
                c["espera_insp"] += e
                t_dia = env.now % DIA
                espera_aprob = (p["hora_aprobacion"] - t_dia) if t_dia < p["hora_aprobacion"] else (DIA - t_dia + p["hora_aprobacion"])
                yield env.timeout(espera_aprob)
                if rng.random() < p["p_error_manual"] and c["retrabajo"] == 0:
                    c["retrabajo"] += 1
                    continue
                break
        # Ejecución del destino
        if destino == "Reparación":
            yield from usar("reparadores", tri(rng, p["reparacion"]), "reparadores")
        elif destino == "Reacondicionamiento":
            yield from usar("operarios", tri(rng, p["reacond"]), "operarios")
        elif destino == "Reventa":
            yield from usar("operarios", tri(rng, p["reventa"]), "operarios")
        else:
            yield env.timeout(tri(rng, p["reciclaje_dias"]) * DIA)
        # Cierre y notificación
        if "notif" in comp:
            yield env.timeout(p["notif_auto_dias"] * DIA)
        else:
            yield env.timeout(tri(rng, p["notif_manual_dias"]) * DIA)
        c["salida"] = env.now
        c["destino"] = destino
        casos.append(c)

    def generador():
        i = 0
        tasa = p["demanda_dia"] / DIA
        while True:
            yield env.timeout(rng.exponential(1 / tasa))
            env.process(caso(i)); i += 1

    env.process(generador())
    env.run(until=horizonte_dias * DIA)
    d = pd.DataFrame(casos)
    d = d[d["llegada"] >= warmup_dias * DIA]
    d["ciclo_dias"] = (d["salida"] - d["llegada"]) / DIA
    t_obs = (horizonte_dias - warmup_dias) * DIA
    return {
        "ciclo_medio": d["ciclo_dias"].mean(),
        "ciclo_p90": d["ciclo_dias"].quantile(0.90),
        "pct_sla": (d["ciclo_dias"] <= p["sla_dias"]).mean() * 100,
        "pct_5d": (d["ciclo_dias"] <= 5).mean() * 100,
        "espera_insp_h": d["espera_insp"].mean() / 60,
        "util_insp": ocupado["inspectores"] / (t_obs * p["n_inspectores"]) * 100,
        "util_rep": ocupado["reparadores"] / (t_obs * p["n_reparadores"]) * 100,
        "util_ope": ocupado["operarios"] / (t_obs * p["n_operarios"]) * 100,
        "pct_retrabajo": (d["retrabajo"] > 0).mean() * 100,
        "casos_cerrados": len(d),
    }


def replicar(p, n_rep=30, semilla0=1000, escenarios=("AS-IS", "TO-BE")):
    filas = []
    for r in range(n_rep):
        for esc in escenarios:
            res = correr(esc, p, semilla0 + r)
            res.update({"escenario": esc, "replica": r + 1})
            filas.append(res)
    return pd.DataFrame(filas)


def comparar(df, metricas):
    a = df[df.escenario == "AS-IS"].sort_values("replica")
    b = df[df.escenario == "TO-BE"].sort_values("replica")
    filas = []
    for m in metricas:
        x, y = a[m].values, b[m].values
        dif = y - x
        n = len(dif)
        t, pt = stats.ttest_rel(y, x)
        w = stats.wilcoxon(y, x)
        ic = stats.t.interval(0.95, n - 1, loc=dif.mean(), scale=stats.sem(dif))
        sw_p = stats.shapiro(dif).pvalue
        dz = dif.mean() / dif.std(ddof=1)
        filas.append({"indicador": m,
                      "asis_media": x.mean(), "asis_de": x.std(ddof=1),
                      "tobe_media": y.mean(), "tobe_de": y.std(ddof=1),
                      "dif_media": dif.mean(), "ic95_inf": ic[0], "ic95_sup": ic[1],
                      "cambio_pct": dif.mean() / x.mean() * 100,
                      "shapiro_p_dif": sw_p, "t": t, "p_t": pt,
                      "wilcoxon_W": w.statistic, "p_wilcoxon": w.pvalue, "d_z": dz})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    metricas = ["ciclo_medio", "ciclo_p90", "pct_sla", "pct_5d", "espera_insp_h", "util_insp", "pct_retrabajo"]
    base = replicar(BASE)
    base.to_csv(f"{OUT}/replicas_base.csv", index=False)
    comp = comparar(base, metricas)
    comp.to_csv(f"{OUT}/comparacion_base.csv", index=False)
    pd.set_option("display.width", 250)
    print(comp.round(4).to_string(index=False))

    # Análisis de contribución por componente (ablación)
    abl = replicar(BASE, escenarios=tuple(ESCENARIOS.keys()))
    abl.to_csv(f"{OUT}/ablacion.csv", index=False)
    print(abl.groupby("escenario")[["ciclo_medio", "ciclo_p90", "pct_sla", "util_insp", "espera_insp_h"]].mean().round(3).to_string())

    # Sensibilidad 1: precisión del clasificador x demanda (solo TO-BE)
    sens_acc = []
    for dem in [20, 28]:
        for acc in [0.60, 0.70, 0.80, round(ACC_IA, 3), 0.95]:
            p = dict(BASE, precision_ia=acc, demanda_dia=dem)
            for r in range(30):
                res = correr("TO-BE", p, 1000 + r); res.update({"precision_ia": acc, "demanda_dia": dem, "replica": r + 1})
                sens_acc.append(res)
    sa = pd.DataFrame(sens_acc)
    sa.to_csv(f"{OUT}/sens_precision.csv", index=False)
    print(sa.groupby(["demanda_dia", "precision_ia"])[["ciclo_medio", "pct_sla", "espera_insp_h", "util_insp"]].mean().round(3))

    # Sensibilidad 2: demanda (+20 %, +40 %)
    sens_dem = []
    for dem in [20, 24, 28]:
        p = dict(BASE, demanda_dia=dem)
        for r in range(30):
            for esc in ["AS-IS", "TO-BE"]:
                res = correr(esc, p, 1000 + r); res.update({"demanda_dia": dem, "escenario": esc, "replica": r + 1})
                sens_dem.append(res)
    sd = pd.DataFrame(sens_dem)
    sd.to_csv(f"{OUT}/sens_demanda.csv", index=False)
    print(sd.groupby(["demanda_dia", "escenario"])[["ciclo_medio", "pct_sla", "espera_insp_h", "util_insp", "util_rep", "util_ope"]].mean().round(3))
    json.dump({k: (v if not isinstance(v, tuple) else list(v)) for k, v in BASE.items()},
              open(f"{OUT}/parametros_base.json", "w"), ensure_ascii=False, indent=2)
