import pickle
from pathlib import Path
from datetime import datetime
import sqlite3
import numpy as np
import streamlit as st
import Orange

st.set_page_config(page_title='Cabify | Cotizador académico', page_icon='🚕', layout='centered')
st.markdown('''<style>.stApp {background:#f7f5fc;color:#211637} [data-testid="stHeader"] {background:#f7f5fc} .stButton button {background:#6534c7;color:white;border:0;border-radius:10px} .stButton button:hover {background:#50259f;color:white} </style>''', unsafe_allow_html=True)
st.title('Cabify | Cotizador inteligente')
st.caption('Prototipo académico · CRISP-DM · Fase 6')
FEATURES = ['distancia_km','duracion_min','lluvia','hora_pico']
DB = Path(__file__).with_name('cotizaciones.db')

def connect():
    con = sqlite3.connect(DB)
    con.execute('CREATE TABLE IF NOT EXISTS quotes (id INTEGER PRIMARY KEY, fecha TEXT, distancia REAL, duracion REAL, lluvia INTEGER, pico INTEGER, tarifa REAL, confirmada INTEGER DEFAULT 0, real REAL)')
    return con

@st.cache_resource
def load_model(data):
    model = pickle.loads(data)
    if not isinstance(model, Orange.base.Model):
        raise ValueError('El archivo no contiene un modelo de Orange.')
    if set(v.name for v in model.original_domain.attributes) != set(FEATURES):
        raise ValueError('El modelo no tiene exactamente las cuatro variables del taller.')
    if model.original_domain.class_var is None or model.original_domain.class_var.name != 'tarifa_usd' or not model.original_domain.class_var.is_continuous:
        raise ValueError('La variable objetivo debe ser tarifa_usd numérica.')
    return model

def predict(model, values):
    row = []
    for var in model.original_domain.attributes:
        val = values[var.name]
        if var.is_discrete:
            labels = [str(x).strip().lower() for x in var.values]
            candidates = ('1','1.0','sí','si','yes','true') if val == 1 else ('0','0.0','no','false')
            idx = next((labels.index(c) for c in candidates if c in labels), None)
            if idx is None:
                raise ValueError(f'Categorías no reconocidas en {var.name}: {var.values}')
            row.append(idx)
        else:
            row.append(float(val))
    table = Orange.data.Table.from_numpy(Orange.data.Domain(model.original_domain.attributes), np.array([row], dtype=float))
    price = float(np.asarray(model(table)).ravel()[0])
    if not np.isfinite(price) or price < 0:
        raise ValueError('El modelo devolvió una tarifa inválida.')
    return price

MODEL_PATH = Path(__file__).with_name('modelo.pkcls')

with st.sidebar:
    st.header('Modelo predictivo')
    model = None
    if MODEL_PATH.exists():
        try:
            model = load_model(MODEL_PATH.read_bytes())
            st.success('Modelo cargado')
            st.write(type(model).__name__)
        except Exception as e:
            st.error(str(e))
    else:
        st.warning('No se encontró modelo.pkcls en el repositorio.')
    st.caption('MAE en validación del taller: USD 2,495. Prueba final independiente pendiente de documentar.')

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
        st.info('Carga el modelo entrenado de Orange para habilitar las predicciones reales.')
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
        import pandas as pd
        df=pd.DataFrame(rows,columns=['ID','Fecha','Distancia','Duración','Lluvia','Hora pico','Tarifa estimada','Confirmada','Tarifa observada'])
        st.dataframe(df,hide_index=True,use_container_width=True)
        st.download_button('Exportar registro CSV',df.to_csv(index=False).encode('utf-8'),'cotizaciones.csv','text/csv')
