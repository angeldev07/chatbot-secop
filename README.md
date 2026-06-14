# Consultor de Riesgo Contractual — SECOP II

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chatbot-secop.streamlit.app)

Chatbot conversacional que predice probabilidad de **atraso en plazo** y
**sobrecosto presupuestal** en contratos de obra pública del SECOP II
Colombia, usando un modelo LightGBM entrenado sobre 48.331 contratos
históricos.

## Autor

**Ángel Gabriel García Rangel** — Código 1152069
Trabajo Dirigido — Programa de Ingeniería de Sistemas
Director: MSc. Nelson Beltrán Galvis
Universidad Francisco de Paula Santander

## Cómo funciona

```
Usuario (texto libre)
   ↓
Gemini 2.5 Flash extrae features estructuradas
   ↓ function_call("predecir_riesgo", {features})
Predictor: winsor + OHE + Frequency + flags + LightGBM + SHAP
   ↓ {atraso: 0.62, sobrecosto: 0.78, top_factores: [...]}
Gemini humaniza respuesta con recomendaciones y limitaciones
   ↓
Usuario
```

## Stack

- **Streamlit** — interfaz web conversacional
- **Gemini 2.5 Flash** — modelo de lenguaje con function calling
- **LightGBM** — motor predictivo (AUC test 0,9091)
- **SHAP** — explicabilidad local (top-3 factores)
- **Python 3.12**

## Métricas del modelo

| Target | AUC test | F1 |
|--------|----------|------|
| `tuvo_atraso` | **0,9091** | 0,8503 |
| `tuvo_sobrecosto` | **0,8338** | 0,8731 |

## Ejecutar localmente

```bash
git clone https://github.com/angeldev07/chatbot-secop.git
cd chatbot-secop
pip install -r requirements.txt

# Configurar API key
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# Editar y pegar tu GEMINI_API_KEY

streamlit run app.py
```

Abre `http://localhost:8501`.

## Deploy en Streamlit Community Cloud

1. Fork este repo a tu cuenta GitHub.
2. Ir a https://share.streamlit.io
3. New app → seleccionar repo + branch `main` + path `app.py`
4. Configurar secrets en **Settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "tu-api-key"
   ```
5. Deploy.

## Limitaciones

- Modelo NO predice si la empresa será adjudicada
- Modelo NO evalúa capacidad técnica específica
- Predicciones basadas en históricos similares, no individuales
- Probabilidades sin calibración formal (Platt/isotonic pendientes)

## Caso de uso de ejemplo

> "Soy una microempresa de construcción en Bogotá. Quiero participar en
> una licitación pública de obra para una vía urbana por 2 mil millones
> COP con duración de 12 meses. Soy pyme y no me asocio con otros.
> ¿Qué riesgo tengo?"

→ El bot responde con probabilidades + factores principales +
recomendaciones contextuales + limitaciones explícitas.

## Licencia

Trabajo académico — Universidad Francisco de Paula Santander 2026.
