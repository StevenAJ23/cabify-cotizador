from pathlib import Path
from datetime import datetime
import sqlite3
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title='Cabify | Cotizador académico', page_icon='🚕', layout='centered')
st.markdown('''<style>.stApp {background:#f7f5fc;color:#211637} [data-testid="stHeader"] {background:#f7f5fc} .stButton button {background:#6534c7;color:white;border:0;border-radius:10px} .stButton button:hover {background:#50259f;color:white} </style>''', unsafe_allow_html=True)
st.title('Cabify | Cotizador inteligente')
st.caption('Prototipo académico · CRISP-DM · Fase 6')
FEATURES = ['distancia_km','duracion_min','lluvia','hora_pico']
TARGET = 'tarifa_usd'
DATA = Path(__file__).with_name('data') / 'Taller_1_Taxis_120500.csv'
DB = Path(__file__).with_name('cotizaciones.db')

def connect():
    con = sqlite3.connect(DB)
    con.execute('CREATE TABLE IF NOT EXISTS quotes (id INTEGER PRIMARY KEY, fecha TEXT, distancia REAL, duracion REAL, lluvia INTEGER, pico INTEGER, tarifa REAL, confirmada INTEGER DEFAULT 0, real REAL)')
    return con

@st.cache_resource(show_spinner='Entrenando el modelo con el dataset del taller...')
def train_model():
    df = pd.read_csv(DATA).dropna(subset=FEATURES + [TARGET])
    X_tr, X_te, y_tr, y_te = train_test_split(df[FEATURES], df[TARGET], test_size=0.2, random_state=42)
    model = XGBRegressor(n_estimators=300, learning_rate=0.1, max_depth=6, random_state=42)
    model.fit(X_tr, y_tr)
    mae = float(mean_absolute_error(y_te, model.predict(X_te)))
    return model, mae, len(X_tr), len(X_te)

def predict(model, values):
    price = float(model.predict(pd.DataFrame([values], columns=FEATURES))[0])
    if not np.isfinite(price) or price < 0:
        raise ValueError('El modelo devolvió una tarifa inválida.')
    return price

with st.sidebar:
    st.header('Modelo predictivo')
    model = None
    try:
        model, mae, n_tr, n_te = train_model()
        st.success('Modelo entrenado')
        st.write('Gradient Boosting (XGBoost)')
        st.caption(f'Entrenado con {n_tr:,} viajes · evaluado con {n_te:,} (20 % reservado).')
        st.metric('MAE en prueba', f'USD {mae:.3f}')
        st.caption('Criterio del taller: MAE ≤ USD 3 — ' + ('cumple.' if mae <= 3 else 'no cumple.'))
    except Exception as e:
        st.error(f'No se pudo entrenar el modelo: {e}')

cot, hist = st.tabs(['Cotizar viaje','Monitoreo'])
with cot:
    st.subheader('Características del viaje')
    with st.form('viaje'):
        a,b = st.columns(2)
        distance = a.number_input('Distancia (km)', min_value=0.1, value=10.0, step=0.5)
        duration = b.number_input('Duración estimada (min)', min_value=1.0, value=25.0, step=1.0)
        rain = a.radio('¿Hay lluvia?', ['No','Sí'], horizontal=True)
        peak = b.radio('¿Hora pico?', ['No','Sí'], horizontal=True)
        submit = st.form_submit_button('Calcular tarifa', use_container_width=True, disabled=model is None)
    if model is None:
        st.info('El modelo no está disponible.')
    if submit and model is not None:
        try:
            price = predict(model, dict(zip(FEATURES,[distance,duration,int(rain=='Sí'),int(peak=='Sí')])))
            with connect() as con:
                cur = con.execute('INSERT INTO quotes(fecha,distancia,duracion,lluvia,pico,tarifa) VALUES(?,?,?,?,?,?)',(datetime.now().isoformat(timespec='seconds'),distance,duration,int(rain=='Sí'),int(peak=='Sí'),price))
                st.session_state['last_quote'] = (cur.lastrowid,price)
        except Exception as e:
            st.error(str(e))
    if 'last_quote' in st.session_state:
        quote_id, price = st.session_state['last_quote']
        st.metric('Última tarifa estimada',f'USD {price:,.2f}')
        if st.button('Confirmar solicitud',key=f'confirm_{quote_id}'):
            with connect() as con:
                con.execute('UPDATE quotes SET confirmada=1 WHERE id=?',(quote_id,))
            st.success('Solicitud registrada como confirmada (simulación).')
with hist:
    st.subheader('Seguimiento del prototipo')
    with connect() as con:
        rows=con.execute('SELECT id,fecha,distancia,duracion,lluvia,pico,tarifa,confirmada,real FROM quotes ORDER BY id DESC').fetchall()
    st.metric('Cotizaciones registradas',len(rows))
    st.metric('Tasa de confirmación simulada',f'{100*sum(r[7] for r in rows)/len(rows):.1f}%' if rows else 'Sin datos')
    errors=[abs(r[6]-r[8]) for r in rows if r[8] is not None]
    st.metric('MAE de seguimiento',f'USD {np.mean(errors):.3f}' if errors else 'Sin tarifas observadas')
    st.caption('El MAE de seguimiento no sustituye la prueba final independiente. La tasa simulada no demuestra resultados comerciales de Cabify.')
    if rows:
        with st.form('observed'):
            rid=st.selectbox('Cotización', [r[0] for r in rows])
            observed=st.number_input('Tarifa observada (USD)',min_value=0.0,step=0.5)
            if st.form_submit_button('Registrar tarifa observada'):
                with connect() as con:
                    con.execute('UPDATE quotes SET real=? WHERE id=?',(observed,rid))
                st.rerun()
        df=pd.DataFrame(rows,columns=['ID','Fecha','Distancia','Duración','Lluvia','Hora pico','Tarifa estimada','Confirmada','Tarifa observada'])
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button('Exportar registro CSV',df.to_csv(index=False).encode('utf-8'),'cotizaciones.csv','text/csv')
