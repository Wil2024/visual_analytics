import warnings
from io import BytesIO

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Simulador Didáctico de Forecasting — Helados Artika",
    layout="wide",
)
st.title("🍦 Simulador Didáctico de Forecasting — Helados Artika (2026–2027)")
st.markdown(
    """
Analiza el desempeño de distintos modelos sobre una serie con **tendencia creciente** y **estacionalidad clara (verano vs. invierno)**.
Entrena con **2020–2024**, evalúa los errores en **2025** (comparando siempre contra el *baseline* **Naive Estacional**) y decide qué modelo usar para proyectar **2026–2027**.
"""
)

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Parámetros del negocio en barra lateral
st.sidebar.header("⚙️ Parámetros del Negocio")
PRECIO_CAJA = st.sidebar.number_input(
    "Precio de venta por caja (S/):", min_value=0.0, value=20.0, step=1.0
)
COSTO_CAJA = st.sidebar.number_input(
    "Costo de producción por caja (S/):", min_value=0.0, value=8.0, step=1.0
)
MARGEN_CAJA = PRECIO_CAJA - COSTO_CAJA
st.sidebar.caption(f"Margen bruto unitario calculado: **S/ {MARGEN_CAJA:,.2f}** por caja")
if MARGEN_CAJA <= 0:
    st.sidebar.warning("El precio de venta es menor o igual al costo de producción.")

NIVEL_SERVICIO = st.sidebar.selectbox(
    "Nivel de Servicio (Stock de Seguridad):", [90, 95, 99], index=1
)

if not PROPHET_AVAILABLE:
    st.sidebar.info("Nota: `Prophet` no está instalado en este entorno.")
if not XGBOOST_AVAILABLE:
    st.sidebar.warning(
        "Nota: `XGBoost` no está instalado. Agrégalo en `requirements.txt` como `xgboost>=2.0.0`."
    )


def calcular_metricas(real: pd.Series, pred: pd.Series) -> dict:
    y_true = np.asarray(real, dtype=float)
    y_pred = np.asarray(pred, dtype=float)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100
    sesgo = np.mean(y_pred - y_true)
    return {
        "MAE (Cajas)": round(float(mae), 1),
        "RMSE (Cajas)": round(float(rmse), 1),
        "MAPE (%)": round(float(mape), 2),
        "Sesgo (Cajas)": round(float(sesgo), 1),
    }


def _crear_features_xgb(df_ts: pd.DataFrame) -> pd.DataFrame:
    df_feat = df_ts.copy()
    df_feat["mes"] = df_feat.index.month
    df_feat["anio"] = df_feat.index.year
    df_feat["lag_1"] = df_feat["y"].shift(1)
    df_feat["lag_2"] = df_feat["y"].shift(2)
    df_feat["lag_3"] = df_feat["y"].shift(3)
    df_feat["lag_12"] = df_feat["y"].shift(12)
    return df_feat


@st.cache_data(show_spinner=False)
def cargar_datos_excel(file_bytes: bytes) -> pd.DataFrame:
    xls = pd.ExcelFile(BytesIO(file_bytes))
    hoja = "Datos_Mensuales" if "Datos_Mensuales" in xls.sheet_names else xls.sheet_names[0]
    df_loaded = pd.read_excel(xls, sheet_name=hoja)
    df_loaded["Fecha"] = pd.to_datetime(df_loaded["Fecha"])
    return df_loaded


@st.cache_data(show_spinner=False)
def ejecutar_modelo_cacheado(
    serie_tuple: tuple,
    index_tuple: tuple,
    steps: int,
    nombre_modelo: str,
    alpha_ic: float,
):
    serie = pd.Series(list(serie_tuple), index=pd.DatetimeIndex(list(index_tuple)))
    serie = serie.asfreq("MS")
    fechas_fut = pd.date_range(
        start=serie.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq="MS"
    )
    z_bi = norm.ppf(1 - alpha_ic / 2)

    if nombre_modelo == "Naive Estacional":
        valores_base = serie.values
        preds = [float(valores_base[-12 + (i % 12)]) for i in range(steps)]
        pred_s = pd.Series(preds, index=fechas_fut)
        resid = (serie - serie.shift(12)).dropna()
        std = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
        k = np.sqrt(np.ceil(np.arange(1, steps + 1) / 12.0))
        return pred_s, pred_s - z_bi * std * k, pred_s + z_bi * std * k

    if nombre_modelo == "Holt-Winters":
        mod = ExponentialSmoothing(
            serie, seasonal="add", seasonal_periods=12, trend="add"
        ).fit()
        pred = mod.forecast(steps=steps)
        std = np.std(mod.resid, ddof=1)
        h = np.sqrt(np.arange(1, steps + 1))
        return pred, pred - z_bi * std * h, pred + z_bi * std * h

    if nombre_modelo == "ARIMA":
        mod = ARIMA(serie, order=(1, 1, 1)).fit()
        fc = mod.get_forecast(steps=steps)
        ci = fc.conf_int(alpha=alpha_ic)
        return fc.predicted_mean, ci.iloc[:, 0], ci.iloc[:, 1]

    if nombre_modelo == "SARIMA":
        mod = SARIMAX(
            serie,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        fc = mod.get_forecast(steps=steps)
        ci = fc.conf_int(alpha=alpha_ic)
        return fc.predicted_mean, ci.iloc[:, 0], ci.iloc[:, 1]

    if nombre_modelo == "Prophet" and PROPHET_AVAILABLE:
        df_p = serie.reset_index()
        df_p.columns = ["ds", "y"]
        mod = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            interval_width=1 - alpha_ic,
        )
        mod.fit(df_p)
        fc = mod.predict(pd.DataFrame({"ds": fechas_fut})).set_index("ds")
        return fc["yhat"], fc["yhat_lower"], fc["yhat_upper"]

    if nombre_modelo == "XGBoost" and XGBOOST_AVAILABLE:
        df_hist = pd.DataFrame({"y": serie.values}, index=serie.index)
        df_feat = _crear_features_xgb(df_hist).dropna()
        feature_cols = ["mes", "anio", "lag_1", "lag_2", "lag_3", "lag_12"]
        mod = XGBRegressor(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=3,
            subsample=0.9,
            random_state=42,
        )
        mod.fit(df_feat[feature_cols], df_feat["y"])

        resid = y_train = df_feat["y"] - mod.predict(df_feat[feature_cols])
        std = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0

        hist_vals = list(serie.values.astype(float))
        preds = []
        for f in fechas_fut:
            fila = pd.DataFrame(
                [
                    {
                        "mes": f.month,
                        "anio": f.year,
                        "lag_1": hist_vals[-1],
                        "lag_2": hist_vals[-2],
                        "lag_3": hist_vals[-3],
                        "lag_12": hist_vals[-12],
                    }
                ]
            )
            yhat = float(mod.predict(fila[feature_cols])[0])
            preds.append(yhat)
            hist_vals.append(yhat)

        pred_s = pd.Series(preds, index=fechas_fut)
        h = np.sqrt(np.arange(1, steps + 1))
        return pred_s, pred_s - z_bi * std * h, pred_s + z_bi * std * h

    raise ValueError(f"Modelo no disponible: {nombre_modelo}")


def correr_modelo(serie: pd.Series, steps: int, nombre_modelo: str, alpha_ic: float):
    return ejecutar_modelo_cacheado(
        tuple(serie.values.tolist()),
        tuple(serie.index.tolist()),
        steps,
        nombre_modelo,
        alpha_ic,
    )


# 1. Carga de datos
st.subheader("1️⃣ Carga del Dataset Didáctico")
archivo = st.file_uploader("Sube el archivo dataset_helados_artika.xlsx", type=["xlsx"])

if archivo:
    df = cargar_datos_excel(archivo.getvalue())

    vista = st.radio(
        "Selecciona qué quieres analizar:",
        ["Total Empresa (3 Sedes)", "Por Sede Individual"],
        horizontal=True,
    )
    if vista == "Por Sede Individual":
        sede_sel = st.selectbox("Sede:", sorted(df["Sede"].unique()))
        df_f = df[df["Sede"] == sede_sel]
    else:
        sede_sel = "Total Empresa"
        df_f = df

    serie_mensual = df_f.groupby("Fecha")["Unidades_Cajas"].sum().asfreq("MS")

    # 2. Gráfico Histórico
    st.subheader(f"2️⃣ Historia de Ventas (2020–2025) — {sede_sel}")
    fig_hist = px.line(
        x=serie_mensual.index,
        y=serie_mensual.values,
        labels={"x": "Mes", "y": "Cajas Vendidas"},
        title="Observa los picos en Verano (Ene–Mar) y las caídas en Invierno (Jun–Ago)",
    )
    fig_hist.update_traces(mode="lines+markers")
    st.plotly_chart(fig_hist, width="stretch")

    # 3. Evaluación de Modelos en 2025
    st.subheader("3️⃣ Evaluación de Errores en 2025: ¿Qué modelo eligen para el negocio?")
    st.caption(
        "Revisen MAE, RMSE, MAPE y Sesgo en 2025. Comparen cada modelo contra Naive Estacional "
        "y elijan conscientemente qué modelo usar en la siguiente sección."
    )

    modelos_disponibles = []
    if XGBOOST_AVAILABLE:
        modelos_disponibles.append("XGBoost")
    modelos_disponibles.extend(["ARIMA", "Naive Estacional", "Holt-Winters", "SARIMA"])
    if PROPHET_AVAILABLE:
        modelos_disponibles.append("Prophet")

    confianza = st.slider("Nivel de Confianza del Intervalo (%):", 90, 99, 95)
    alpha_ic = 1 - confianza / 100.0

    train = serie_mensual.loc["2020-01-01":"2024-12-01"]
    test = serie_mensual.loc["2025-01-01":"2025-12-01"]

    tabla_comp = []
    preds_2025 = {}
    for m in modelos_disponibles:
        p, li, ls = correr_modelo(train, len(test), m, alpha_ic)
        p = pd.Series(np.asarray(p), index=test.index)
        li = pd.Series(np.asarray(li), index=test.index)
        ls = pd.Series(np.asarray(ls), index=test.index)
        met = calcular_metricas(test, p)
        met["Modelo"] = m
        tabla_comp.append(met)
        preds_2025[m] = (p, li, ls)

    # Se mantiene el orden de presentación sin ordenar por error ni destacar el mínimo
    df_comp = pd.DataFrame(tabla_comp).set_index("Modelo")
    st.dataframe(df_comp, width="stretch")

    modelo_elegido = st.selectbox(
        "Selecciona el modelo que tu equipo decide utilizar para proyectar 2026–2027:",
        options=modelos_disponibles,
        index=0,
    )

    p_sel, li_sel, ls_sel = preds_2025[modelo_elegido]
    fig_val = go.Figure()
    fig_val.add_trace(
        go.Scatter(
            x=test.index,
            y=test.values,
            name="Venta Real 2025",
            mode="lines+markers",
            line=dict(width=3),
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=test.index,
            y=p_sel.values,
            name=f"Pronóstico {modelo_elegido}",
            mode="lines+markers",
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=test.index,
            y=ls_sel.values,
            name=f"Límite Superior ({confianza}%)",
            line=dict(dash="dash"),
        )
    )
    fig_val.add_trace(
        go.Scatter(
            x=test.index,
            y=li_sel.values,
            name=f"Límite Inferior ({confianza}%)",
            line=dict(dash="dash"),
        )
    )
    fig_val.update_layout(
        title=f"Comparación Real vs. {modelo_elegido} en 2025",
        xaxis_title="Mes (2025)",
        yaxis_title="Cajas",
    )
    st.plotly_chart(fig_val, width="stretch")

    # 4. Pronóstico 2026-2027 y Decisiones de Negocio
    st.subheader(f"4️⃣ Pronóstico Futuro 2026–2027 con {modelo_elegido}")
    fechas_26_27 = pd.date_range(start="2026-01-01", periods=24, freq="MS")
    fc_fut, li_fut, ls_fut = correr_modelo(serie_mensual, 24, modelo_elegido, alpha_ic)

    rmse_val = df_comp.loc[modelo_elegido, "RMSE (Cajas)"]
    z_ss = norm.ppf(NIVEL_SERVICIO / 100.0)
    stock_seguridad = int(np.ceil(z_ss * rmse_val))

    pron_int = np.maximum(np.round(np.asarray(fc_fut)).astype(int), 0)
    li_int = np.maximum(np.round(np.asarray(li_fut)).astype(int), 0)
    ls_int = np.maximum(np.round(np.asarray(ls_fut)).astype(int), 0)

    df_out = pd.DataFrame(
        {
            "Pronostico_Cajas": pron_int,
            "Limite_Inferior_Cajas": li_int,
            "Limite_Superior_Cajas": ls_int,
            "Stock_Seguridad_Cajas": stock_seguridad,
            "Produccion_Total_Sugerida": pron_int + stock_seguridad,
            "Ventas_Proyectadas_Soles": np.round(pron_int * PRECIO_CAJA, 2),
            "Margen_Bruto_Proyectado_Soles": np.round(pron_int * MARGEN_CAJA, 2),
            "Margen_Bruto_LI_Soles": np.round(li_int * MARGEN_CAJA, 2),
            "Costo_Stock_Seguridad_Soles": round(stock_seguridad * COSTO_CAJA, 2),
        },
        index=fechas_26_27,
    )
    df_out.index.name = "Fecha"

    fig_fut = px.line(
        df_out,
        y=["Pronostico_Cajas", "Limite_Inferior_Cajas", "Limite_Superior_Cajas"],
        title=f"Proyección de Demanda 2026–2027 (Cajas) — {sede_sel}",
        labels={"value": "Cajas de Helado", "variable": "Escenario"},
    )
    st.plotly_chart(fig_fut, width="stretch")

    st.success(
        f"📦 **Regla de Inventario ({NIVEL_SERVICIO}% Nivel de Servicio, z = {z_ss:.3f}):** "
        f"Mantener **{stock_seguridad} cajas extra** como Stock de Seguridad en cámara de frío "
        f"(Costo de producción inmovilizado: **S/ {stock_seguridad * COSTO_CAJA:,.2f}**)."
    )

    ene_2027 = df_out.loc["2027-01-01"]
    diff_margen_ene27 = (
        ene_2027["Margen_Bruto_Proyectado_Soles"] - ene_2027["Margen_Bruto_LI_Soles"]
    )
    st.info(
        f"🔎 **Referencia Enero 2027 ({modelo_elegido}):** Pronóstico base de "
        f"**{int(ene_2027['Pronostico_Cajas']):,} cajas** (Límite Inferior: "
        f"**{int(ene_2027['Limite_Inferior_Cajas']):,} cajas**). "
        f"Margen bruto proyectado: **S/ {ene_2027['Margen_Bruto_Proyectado_Soles']:,.2f}** vs. "
        f"**S/ {ene_2027['Margen_Bruto_LI_Soles']:,.2f}** en el Límite Inferior "
        f"(diferencia de **S/ {diff_margen_ene27:,.2f}**)."
    )

    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df_out.to_excel(writer, sheet_name="Pronostico_2026_2027")
        df_comp.to_excel(writer, sheet_name="Evaluacion_2025")
    buffer.seek(0)

    st.download_button(
        label=f"⬇️ Descargar Resultados ({modelo_elegido} - {sede_sel}).xlsx",
        data=buffer,
        file_name=f"pronostico_helados_{modelo_elegido.replace(' ', '_')}_{sede_sel.replace(' ', '_')}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
