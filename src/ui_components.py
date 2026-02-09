
import streamlit as st

def render_sidebar():
    """Render the sidebar configuration."""
    st.sidebar.header("⚙️ Настройки")
    
    st.sidebar.divider()
    
    # Task Selection
    task_type = st.sidebar.selectbox(
        "Тип задачи (Task Type)",
        options=["continual", "structured"],
        format_func=lambda x: "Непрерывное (Natural Language)" if x == "continual" else "Структурированное (Few-Shot)"
    )
    
    params = {"task_type": task_type}
    
    if task_type == "continual":
        scenario = st.sidebar.selectbox(
            "Сценарий",
            options=["natural_language", "grid_world", "grid_world_latent"],
            format_func=lambda x: {
                "natural_language": "Естественный язык",
                "grid_world": "Grid World (Навигация)",
                "grid_world_latent": "Latent Grid (Скрытая структура)"
            }[x]
        )
        params["scenario"] = scenario
        
        # Context Length slider
        max_val = 2048 if scenario == "grid_world_latent" else 1024
        context_len = st.sidebar.slider(
            "Длина контекста (Context Length)",
            min_value=64,
            max_value=max_val,
            value=256,
            step=64
        )
        params["context_length"] = context_len
        
    else:  # Structured
        params["scenario"] = "few_shot"
        num_shots = st.sidebar.slider(
            "Количество примеров (Few-Shot Examples)",
            min_value=0,
            max_value=8,
            value=3
        )
        params["num_shots"] = num_shots
        
    return params

def render_about_tab():
    """Render the 'About Project' tab content."""
    st.markdown("""
    ## ℹ️ О проекте
    
    ### Цель
    Это приложение демонстрирует, как Large Language Models (LLM) динамически меняют свою внутреннюю геометрию представлений в зависимости от структуры задачи. Оно визуализирует ключевое открытие: LLM ведут себя как «швейцарский нож» — выбирая разные стратегии для задач непрерывного прогнозирования и структурированного обучения.
    
    ### Основа исследования
    **Статья:** *Context Structure Reshapes the Representational Geometry of Language Models*  
    **Авторы:** Eghbal A. Hosseini (Google DeepMind), Yuxuan Li, Yasaman Bahri, Declan Campbell, Andrew Kyle Lampinen.
    
    ### Как это работает
    Демонстрация симулирует геометрию нейронных траекторий на основе выводов статьи:
    1. **Кривизна (Curvature):** Измеряет углы между последовательными векторами переходов скрытых состояний.
    2. **Выпрямление (Straightening):** Разница кривизны между ранними и глубокими слоями.
    3. **Зависимость от задачи:** Показывает дихотомию между обычным текстом и few-shot задачами.
    
    ### Ключевые метрики
    - **Straightening Score (S):** Чем выше значение, тем прямее траектория в глубоких слоях.
    - **Menger Straightening:** Геометрическая мера "прямолинейности" (через радиус описанной окружности).
    - **Effective Dimensionality:** Оценка размерности, необходимой для описания вариативности данных.
    """)

def render_how_to_test_tab():
    """Render the 'How to interact' tab content."""
    st.markdown("""
    ## 🧪 Как провести тест
    
    ### 1. Непрерывное прогнозирование (Continual Prediction)
    Используйте этот режим для текстов или навигации.
    - Выберите **Task Type** -> **Непрерывное**.
    - Выберите сценарий (например, **Естественный язык**).
    - Изменяйте **Длину контекста** ползунком.
    - **Наблюдение:** С увеличением контекста траектория должна становиться визуально "прямее", а *Straightening Score* расти.
    
    ### 2. Структурированное прогнозирование (Few-Shot)
    Используйте этот режим для задач "Вопрос-Ответ".
    - Выберите **Task Type** -> **Структурированное**.
    - Изменяйте количество примеров (Shots).
    - **Наблюдение:**
        - Фаза **Learning/Transition** (обучение на примерах) показывает рост выпрямления.
        - Фаза **Question** (сам вопрос) показывает падение выпрямления при переходе от 0 к 1 примеру.
    """)
