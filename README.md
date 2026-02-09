
# 🧠 LLM Representational Geometry Explorer

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)

Интерактивный инструмент для визуализации того, как **Large Language Models (LLM)** меняют свою внутреннюю геометрию представлений в зависимости от структуры задачи.

Проект основан на исследовании Google DeepMind и Princeton Univercity:  
📄 **Context Structure Reshapes the Representational Geometry of Language Models**  
*Авторы: Eghbal A. Hosseini, Yuxuan Li, Yasaman Bahri, Declan Campbell, Andrew Kyle Lampinen.*

---

## 🎯 О проекте

Это приложение демонстрирует феномен «Швейцарского ножа» в LLM: модели используют разные стратегии обработки информации в зависимости от контекста.

### Ключевые возможности:
1. **Визуализация траекторий**: 3D PCA проекции скрытых состояний модели.
2. **Анализ кривизны**: Графики кривизны (Curvature) по слоям и метрики выпрямления (Straightening Score).
3. **Два режима работы**:
   - **Continual Prediction** (Непрерывное прогнозирование): Тексты, навигация.
   - **Structured Prediction** (Структурированное прогнозирование): Few-shot задачи.

> **Важно:** Приложение использует математическую симуляцию нейронных траекторий на основе статистических данных из оригинальной статьи, так как получение реальных hidden states для больших контекстов в браузере технически невозможно без тяжелых GPU.

---

## 🚀 Быстрый старт

### Требования
- Python 3.10+
- Python 3.10+

### Установка

1. **Создайте и активируйте виртуальное окружение:**
   
   *Windows (Git Bash):*
   ```bash
   python -m venv .venv
   source .venv/Scripts/activate
   ```
   
   *Linux/macOS:*
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Установите зависимости:**
   ```bash
   pip install -r requirements.txt
   ```

### Запуск

```bash
streamlit run app.py
```

---

## 🧪 Как использовать

### 1. Непрерывное прогнозирование (Continual Prediction)
Моделирование того, как модель "выпрямляет" свои представления по мере поступления контекста.
- Перейдите в режим **Continual**.
- Выберите сценарий (например, **Natural Language**).
- Двигайте ползунок **Context Length**.
- **Наблюдайте**, как траектория становится более прямой, а *Straightening Score* растет.

### 2. Структурированное прогнозирование (Few-Shot)
Анализ изменения стратегии при решении задач по аналогии.
- Перейдите в режим **Structured**.
- Изменяйте количество примеров (Shots).
- **Заметьте**, как выпрямление падает на фазе "Вопроса" (Question Phase), что указывает на переключение механизма обработки.

---

## 🛠 Технический стек

- **Core**: Python, NumPy (геометрические вычисления)
- **UI**: Streamlit
- **Viz**: Plotly (3D/2D графики)
- **Quality**: Ruff, Vulture

---

## 📄 Лицензия

Этот проект является образовательной демонстрацией на основе открытых научных данных.
