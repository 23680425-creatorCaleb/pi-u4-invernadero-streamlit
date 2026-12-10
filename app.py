import math
import numpy as np
import pandas as pd
import streamlit as st
import statsmodels.api as sm
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="PI-U4 | Invernadero Inteligente (Streamlit)",
    page_icon="🌱",
    layout="wide"
)

st.title("PI-U4: Optimización Inferencial del Rendimiento Agrícola y Eficiencia de Riego")
st.caption("Análisis y Exploración de Datos (INC-2505) • Telemetría, Regresión OLS, Inferencia y Dashboard")


# =====================================================================
# FASE 1: SIMULACIÓN DETERMINISTA DE TELEMETRÍA (N = 100 PARCELAS)
# =====================================================================
@st.cache_data
def generar_telemetria_parcelas(n_parcelas: int = 100, semilla: float = 0.42) -> pd.DataFrame:
    # Semilla determinista alineada con el algoritmo de diseño del PDF
    seed_int = int(round(semilla * 10000)) if 0 < semilla < 1 else int(semilla)
    rng = np.random.default_rng(seed=seed_int)

    parcela_id = np.arange(1, n_parcelas + 1)
    volumen_riego = np.round(rng.uniform(100.0, 300.0, size=n_parcelas), 2)
    fertilizante_kg = np.round(rng.uniform(50.0, 150.0, size=n_parcelas), 2)
    temperatura_c = np.round(rng.uniform(18.0, 32.0, size=n_parcelas), 2)

    prob_trat = rng.uniform(0.0, 1.0, size=n_parcelas)
    tipo_tratamiento = np.where(prob_trat < 0.50, "Tratamiento_A", "Tratamiento_B")

    beta_0 = 5.0
    beta_1 = 0.035   # +3.5 ton/ha por cada 100 m3/ha de riego
    beta_2 = 0.020   # +1.0 ton/ha por cada 50 kg/ha de fertilizante
    efecto_trat = np.where(tipo_tratamiento == "Tratamiento_B", 1.8, 0.0)
    ruido = rng.uniform(-0.8, 0.8, size=n_parcelas)

    rendimiento_ton = np.round(
        beta_0
        + (beta_1 * volumen_riego)
        + (beta_2 * fertilizante_kg)
        + efecto_trat
        + ruido,
        2
    )

    return pd.DataFrame({
        "parcela_id": parcela_id,
        "volumen_riego": volumen_riego,
        "fertilizante_kg": fertilizante_kg,
        "temperatura_c": temperatura_c,
        "tipo_tratamiento": tipo_tratamiento,
        "rendimiento_ton": rendimiento_ton
    })


# =====================================================================
# FUNCIONES INFERENCIALES (PRUEBA t DE WELCH E IC 95% PARA μ_B - μ_A)
# =====================================================================
def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _beta_incompleta_regularizada(x: float, a: float, b: float) -> float:
    """Evalúa I_x(a, b) mediante fracción continua de Lentz (alta precisión)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    # Simetría para acelerar convergencia
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _beta_incompleta_regularizada(1.0 - x, b, a)

    front = math.exp(
        a * math.log(x) + b * math.log(1.0 - x) - _log_beta(a, b)
    ) / a

    # Fracción continua
    f = 1.0
    c = 1.0
    d = 0.0
    for m in range(1, 201):
        # Paso par
        m2 = 2 * m
        aa = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        f *= d * c

        # Paso impar
        aa = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        f *= delta
        if abs(delta - 1.0) < 1e-12:
            break

    return min(max(front * (f - 1.0), 0.0), 1.0)


def cdf_t_student(t_val: float, df: float) -> float:
    """Función de distribución acumulada F_t(t; df)."""
    if df <= 0:
        return 0.5
    x = df / (df + t_val * t_val)
    ibeta = _beta_incompleta_regularizada(x, df / 2.0, 0.5)
    if t_val >= 0.0:
        return 1.0 - 0.5 * ibeta
    return 0.5 * ibeta


def inv_cdf_t_student(prob: float, df: float) -> float:
    """Inversa de t-Student por bisección en [-20, 20]."""
    lo, hi = -20.0, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if cdf_t_student(mid, df) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def prueba_t_tratamientos(grupo_b: np.ndarray, grupo_a: np.ndarray, confianza: float = 0.95) -> dict:
    """
    Contrasta H0: mu_B - mu_A <= 0 vs H1: mu_B - mu_A > 0 (prueba t de Welch).
    """
    n_b, n_a = len(grupo_b), len(grupo_a)
    if n_b < 2 or n_a < 2:
        return {
            "t_stat": 0.0, "p_val_unilateral": 1.0, "gl": 1.0,
            "diff_medias": 0.0, "ic_low": 0.0, "ic_high": 0.0,
            "media_a": float(np.mean(grupo_a)) if n_a > 0 else 0.0,
            "media_b": float(np.mean(grupo_b)) if n_b > 0 else 0.0
        }

    media_b = float(np.mean(grupo_b))
    media_a = float(np.mean(grupo_a))
    var_b = float(np.var(grupo_b, ddof=1))
    var_a = float(np.var(grupo_a, ddof=1))

    se_diff = math.sqrt((var_b / n_b) + (var_a / n_a))
    diff_medias = media_b - media_a

    if se_diff == 0.0:
        t_stat = 0.0
        gl = float(n_b + n_a - 2)
        p_val_uni = 0.0 if diff_medias > 0 else 1.0
        margen = 0.0
    else:
        t_stat = diff_medias / se_diff
        num = ((var_b / n_b) + (var_a / n_a)) ** 2
        den = ((var_b / n_b) ** 2) / (n_b - 1) + ((var_a / n_a) ** 2) / (n_a - 1)
        gl = num / den if den > 0 else float(n_b + n_a - 2)
        p_val_uni = max(min(1.0 - cdf_t_student(t_stat, gl), 1.0), 0.0)
        t_crit = inv_cdf_t_student(1.0 - (1.0 - confianza) / 2.0, gl)
        margen = t_crit * se_diff

    return {
        "t_stat": t_stat,
        "p_val_unilateral": p_val_uni,
        "gl": gl,
        "diff_medias": diff_medias,
        "ic_low": diff_medias - margen,
        "ic_high": diff_medias + margen,
        "media_a": media_a,
        "media_b": media_b
    }


# =====================================================================
# BARRA LATERAL: CONTROLES INTERACTIVOS EN TIEMPO REAL (FASE 5)
# =====================================================================
st.sidebar.header("Filtros y Parámetros de Simulación")
df_base = generar_telemetria_parcelas(n_parcelas=100, semilla=0.42)

tratamientos_sel = st.sidebar.multiselect(
    "Tipo de tratamiento (tipo_tratamiento)",
    options=["Tratamiento_A", "Tratamiento_B"],
    default=["Tratamiento_A", "Tratamiento_B"]
)

rango_riego = st.sidebar.slider(
    "Volumen de riego (m³/ha)",
    min_value=float(df_base["volumen_riego"].min()),
    max_value=float(df_base["volumen_riego"].max()),
    value=(float(df_base["volumen_riego"].min()), float(df_base["volumen_riego"].max()))
)

rango_fert = st.sidebar.slider(
    "Fertilizante aplicado (kg/ha)",
    min_value=float(df_base["fertilizante_kg"].min()),
    max_value=float(df_base["fertilizante_kg"].max()),
    value=(float(df_base["fertilizante_kg"].min()), float(df_base["fertilizante_kg"].max()))
)

df_filtrado = df_base[
    (df_base["tipo_tratamiento"].isin(tratamientos_sel))
    & (df_base["volumen_riego"].between(rango_riego[0], rango_riego[1]))
    & (df_base["fertilizante_kg"].between(rango_fert[0], rango_fert[1]))
].copy()

if len(df_filtrado) < 5:
    st.warning("Amplía los filtros en la barra lateral para tener al menos 5 parcelas y calcular los modelos.")
    st.stop()


# =====================================================================
# FASE 2 Y FASE 3: REGRESIÓN OLS + PRUEBA t-STUDENT
# =====================================================================
rend_prom_global = float(df_filtrado["rendimiento_ton"].mean())

# Codificación numérica de tratamiento para OLS múltiple (Tratamiento_B = 1, Tratamiento_A = 0)
df_filtrado["es_tratamiento_b"] = (df_filtrado["tipo_tratamiento"] == "Tratamiento_B").astype(float)

X_cols = ["volumen_riego", "fertilizante_kg", "es_tratamiento_b"]
X_df = df_filtrado[X_cols].astype(float)
y_s = df_filtrado["rendimiento_ton"].astype(float)

X_sm = sm.add_constant(X_df, has_constant="add")
modelo_ols = sm.OLS(y_s, X_sm).fit()
r2_adj_pct = float(modelo_ols.rsquared_adj * 100.0)

sk_model = LinearRegression().fit(X_df, y_s)
y_pred = pd.Series(sk_model.predict(X_df), index=df_filtrado.index)
rmse_ton = float(np.sqrt(mean_squared_error(y_s, y_pred)))
residuos = y_s - y_pred

# Prueba t-Student de dos muestras independientes (Tratamiento_B vs Tratamiento_A)
vals_a = df_filtrado[df_filtrado["tipo_tratamiento"] == "Tratamiento_A"]["rendimiento_ton"].to_numpy()
vals_b = df_filtrado[df_filtrado["tipo_tratamiento"] == "Tratamiento_B"]["rendimiento_ton"].to_numpy()

res_t = prueba_t_tratamientos(vals_b, vals_a, confianza=0.95)
p_valor_inferencial = res_t["p_val_unilateral"]


# =====================================================================
# FASE 5 (PARTE 1): 3 TARJETAS KPI DE RESUMEN EN LA PARTE SUPERIOR
# =====================================================================
kpi1, kpi2, kpi3 = st.columns(3)
kpi1.metric(
    "Rendimiento Promedio Global",
    f"{rend_prom_global:.2f} ton/ha",
    delta=f"n = {len(df_filtrado)} parcelas"
)
kpi2.metric(
    "Porcentaje R² Ajustado del Modelo",
    f"{r2_adj_pct:.2f}%",
    delta=f"RMSE: {rmse_ton:.2f} ton/ha"
)
kpi3.metric(
    "P-Valor de la Prueba Inferencial",
    f"{p_valor_inferencial:.4e}",
    delta=f"t = {res_t['t_stat']:.2f} | Δμ = {res_t['diff_medias']:+.2f}"
)

st.divider()


# =====================================================================
# FASE 4 Y FASE 5 (PARTE 2): 4 GRÁFICAS EN CUADRÍCULA 2x2
# =====================================================================
sns.set_theme(style="whitegrid")

# Fila 1: Gráfica 1 (Heatmap Pearson) y Gráfica 2 (Dispersión Riego vs Rendimiento + OLS)
c1_1, c1_2 = st.columns(2)

with c1_1:
    st.subheader("1. Mapa de Calor de Correlación (Pearson)")
    cols_corr = ["volumen_riego", "fertilizante_kg", "temperatura_c", "rendimiento_ton"]
    matriz_r = df_filtrado[cols_corr].corr(method="pearson")
    fig1, ax1 = plt.subplots(figsize=(6, 4))
    sns.heatmap(matriz_r, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax1)
    ax1.set_title("Matriz de Correlación de Pearson (r)")
    st.pyplot(fig1)
    plt.close(fig1)

with c1_2:
    st.subheader("2. Dispersión con Línea de Regresión OLS")
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    sns.regplot(
        data=df_filtrado,
        x="volumen_riego",
        y="rendimiento_ton",
        scatter_kws={"alpha": 0.65, "color": "#1f77b4"},
        line_kws={"color": "#d62728", "linewidth": 2},
        ax=ax2
    )
    ax2.set_xlabel("Volumen de Riego (m³/ha)")
    ax2.set_ylabel("Rendimiento (ton/ha)")
    ax2.set_title("Volumen de Riego vs. Rendimiento (Ajuste OLS)")
    st.pyplot(fig2)
    plt.close(fig2)

# Fila 2: Gráfica 3 (Boxplot A vs B) y Gráfica 4 (Histograma + KDE de Residuos)
c2_1, c2_2 = st.columns(2)

with c2_1:
    st.subheader("3. Diagrama de Cajas Comparativo (A vs. B)")
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    sns.boxplot(
        data=df_filtrado,
        x="tipo_tratamiento",
        y="rendimiento_ton",
        order=["Tratamiento_A", "Tratamiento_B"],
        palette=["#7f8c8d", "#2ecc71"],
        ax=ax3
    )
    medias_trat = df_filtrado.groupby("tipo_tratamiento")["rendimiento_ton"].mean()
    for idx, nombre in enumerate(["Tratamiento_A", "Tratamiento_B"]):
        if nombre in medias_trat.index:
            ax3.scatter(idx, medias_trat[nombre], color="black", zorder=5, label="Media" if idx == 0 else "")
    ax3.set_xlabel("Tipo de Tratamiento")
    ax3.set_ylabel("Rendimiento (ton/ha)")
    ax3.set_title("Rendimiento por Tratamiento (Boxplot)")
    st.pyplot(fig3)
    plt.close(fig3)

with c2_2:
    st.subheader("4. Histograma y Densidad de Residuos")
    fig4, ax4 = plt.subplots(figsize=(6, 4))
    sns.histplot(residuos, kde=True, bins=15, color="#8e44ad", ax=ax4)
    ax4.axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="Residuo = 0")
    ax4.set_xlabel("Residuo (Y_real - Ŷ_predicho)")
    ax4.set_ylabel("Frecuencia")
    ax4.set_title("Diagnóstico de Residuos del Modelo")
    ax4.legend()
    st.pyplot(fig4)
    plt.close(fig4)


# =====================================================================
# DICTAMEN INFERENCIAL (FASE 3) Y TABLA / RESUMEN OLS
# =====================================================================
st.divider()
st.subheader("Veredicto de Ingeniería Inferencial (H0: μ_B - μ_A ≤ 0 vs. H1: μ_B - μ_A > 0)")

col_inf1, col_inf2 = st.columns(2)
with col_inf1:
    st.write(f"- **Media Tratamiento_A:** `{res_t['media_a']:.2f} ton/ha`")
    st.write(f"- **Media Tratamiento_B:** `{res_t['media_b']:.2f} ton/ha`")
    st.write(f"- **Diferencia observada (μ_B - μ_A):** `{res_t['diff_medias']:+.2f} ton/ha`")
    st.write(f"- **IC 95% para la diferencia de medias:** `[{res_t['ic_low']:.4f}, {res_t['ic_high']:.4f}] ton/ha`")
    st.write(f"- **Estadístico t (Welch):** `{res_t['t_stat']:.4f}` (`gl ≈ {res_t['gl']:.1f}`) | **p-valor (unilateral):** `{p_valor_inferencial:.6e}`")

with col_inf2:
    if len(vals_a) >= 2 and len(vals_b) >= 2 and p_valor_inferencial < 0.05:
        st.success(
            "Decisión técnica (α = 0.05): Se RECHAZA H0. El Tratamiento_B (bio-estimulante) "
            "incrementa de forma estadísticamente significativa el rendimiento promedio, "
            "respaldando su escalamiento operativo."
        )
    else:
        st.info(
            "Decisión técnica (α = 0.05): Con el subconjunto actual filtrado no hay evidencia "
            "suficiente para rechazar H0 (o faltan datos en uno de los grupos)."
        )

with st.expander("Ver tabla de telemetría (N = 100 parcelas) y resumen OLS"):
    st.dataframe(df_filtrado.drop(columns=["es_tratamiento_b"]), use_container_width=True)
    st.text(modelo_ols.summary().tables[1].as_text())