# Cabify | Cotizador académico

Prototipo académico (CRISP-DM, fase 6) que estima la tarifa de un viaje con un modelo Gradient Boosting. Aplicación no oficial, sin conexión a Cabify.

## Modelo
Al arrancar, la app entrena un Gradient Boosting (XGBoost) con `data/Taller_1_Taxis_120500.csv` (variables `distancia_km`, `duracion_min`, `lluvia`, `hora_pico`; objetivo `tarifa_usd`), reservando el 20 % para calcular el MAE de prueba que se muestra en la barra lateral (≈ USD 2,50).

## Ejecutar en local (Python 3.12)
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Despliegue
Streamlit Community Cloud → New app → este repositorio, rama `main`, archivo `app.py`, Python 3.12.

El historial de *Monitoreo* se guarda en SQLite y se reinicia cuando la app en la nube se reinicia.
