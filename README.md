# Cabify | Cotizador académico

Prototipo académico (CRISP-DM, fase 6) que estima la tarifa de un viaje con un modelo Gradient Boosting entrenado en Orange. Aplicación no oficial, sin conexión a Cabify.

## Modelo
La app carga `modelo.pkcls` desde esta carpeta. En Orange: conectar la salida *Model* del Gradient Boosting al widget *Save Model* y guardarlo como `modelo.pkcls`. Variables: `distancia_km`, `duracion_min`, `lluvia`, `hora_pico`; objetivo `tarifa_usd`.

## Ejecutar en local (Python 3.12)
```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Despliegue
Streamlit Community Cloud → New app → este repositorio, rama `main`, archivo `app.py`, Python 3.12.

MAE de validación del taller: USD 2,495. La prueba final independiente (20 % reservado) está pendiente de documentar. El historial de *Monitoreo* se guarda en SQLite y se reinicia cuando la app en la nube se reinicia.
