import streamlit as st
import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool
from langchain_openai import ChatOpenAI

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="Abductive Engine | OpenRouter", page_icon="🧠", layout="wide")

st.title("🧠 Motor Abductivo (OpenRouter Edition)")
st.markdown("---")

# --- SIDEBAR: CONFIGURACIÓN DE LLAVES ---
with st.sidebar:
    st.header("🔑 Configuración de API")
    openrouter_key = st.text_input("OpenRouter API Key", type="password")
    serper_key = st.text_input("Serper API Key (Búsqueda)", type="password")
    
    st.divider()
    
    # Selección de modelo de OpenRouter
    # Ejemplos: "anthropic/claude-3.5-sonnet", "google/gemini-pro-1.5", "openai/gpt-4o"
    modelo_id = st.selectbox(
        "Seleccionar Modelo de OpenRouter",
        [
            "google/gemini-pro-1.5", 
            "anthropic/claude-3.5-sonnet", 
            "openai/gpt-4o",
            "meta-llama/llama-3-70b-instruct"
        ]
    )
    st.caption("Asegúrese de que el modelo seleccionado esté disponible en su cuenta de OpenRouter.")

# --- INTERFAZ PRINCIPAL ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Entrada de Análisis Estratégico")
    contexto = st.text_input("Contexto", value="Mercado Editorial KDP 2026")
    anomalia = st.text_area("Hecho Sorprendente", 
                           placeholder="Ej: Ventas negativas con alto tiempo de lectura...")
    
    ejecutar = st.button("🚀 Iniciar Ciclo Abductivo")

# --- LÓGICA DE EJECUCIÓN ---
if ejecutar:
    if not openrouter_key or not serper_key:
        st.error("⚠️ Se requieren ambas API Keys para continuar.")
    else:
        # Configuración de Entorno
        os.environ["SERPER_API_KEY"] = serper_key
        
        # Configuración del LLM vía OpenRouter
        # CrewAI usa LangChain internamente, configuramos la base_url para apuntar a OpenRouter
        llm = ChatOpenAI(
            model=modelo_id,
            openai_api_key=openrouter_key,
            openai_api_base="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "http://localhost:8501", # Obligatorio para OpenRouter
                "X-Title": "Abductive Engine ABC",
            }
        )

        search_tool = SerperDevTool()

        # --- DEFINICIÓN DE AGENTES ---
        investigador = Agent(
            role='Sabueso de Datos',
            goal='Encontrar evidencias externas y noticias técnicas sobre la anomalía.',
            backstory='Experto en minería de datos web. No especula, solo reporta hechos.',
            tools=[search_tool],
            llm=llm,
            verbose=True
        )

        abductor = Agent(
            role='Arquitecto de Ingenio',
            goal='Generar la hipótesis abductiva más brillante basada en los hechos.',
            backstory='Inspirado en Peirce y Gracián. Encuentra la regla oculta tras el desorden.',
            llm=llm,
            verbose=True
        )

        critico = Agent(
            role='Auditor de Lógica',
            goal='Falsar y refinar la hipótesis para asegurar su viabilidad estratégica.',
            backstory='Escéptico radical. Su meta es que la conclusión sea a prueba de errores.',
            llm=llm,
            verbose=True
        )

        # --- TAREAS ---
        t1 = Task(
            description=f"Investiga en la web: {anomalia}. Contexto: {contexto}.",
            agent=investigador,
            expected_output="Resumen de hallazgos factuales y noticias relevantes."
        )

        t2 = Task(
            description="Basado en los hallazgos, crea la hipótesis abductiva y una acción de ingenio.",
            agent=abductor,
            expected_output="Informe: Hecho Sorprendente -> Hipótesis -> Acción sugerida."
        )

        t3 = Task(
            description="Critica la hipótesis. Asigna un porcentaje de confianza y sugiere ajustes.",
            agent=critico,
            expected_output="Veredicto final consolidado."
        )

        # --- EJECUCIÓN ---
        with st.spinner("Conectando con OpenRouter y procesando lógica..."):
            crew = Crew(
                agents=[investigador, abductor, critico],
                tasks=[t1, t2, t3],
                process=Process.sequential
            )
            resultado = crew.start()

        with col2:
            st.subheader("Resultado de la Inteligencia")
            st.success("Análisis finalizado")
            st.markdown(resultado)

st.markdown("---")
st.caption("ABC Smart Prospectives | Lógica Abductiva Aplicada")
