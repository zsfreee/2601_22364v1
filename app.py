
import streamlit as st
from src.ui_components import render_sidebar, render_about_tab, render_how_to_test_tab
from src.geometry import compute_straightening
from src.simulation import (
    simulate_trajectory_continual, 
    simulate_trajectory_structured, 
    Scenario
)
from src.visualization import (
    plot_trajectory_3d, 
    plot_curvature_by_layer, 
    plot_phase_straightening
)


# Page Setup
st.set_page_config(
    page_title="LLM Geometry Explorer",
    page_icon="🧠",
    layout="wide"
)

def main():
    st.title("🧠 LLM Representational Geometry Explorer")
    st.caption("Визуализация изменения геометрии представлений LLM в зависимости от структуры задачи")
    
    # Sidebar
    params = render_sidebar()
    
    # Tabs
    tab_demo, tab_about, tab_test = st.tabs(["📊 Демонстрация", "ℹ️ О проекте", "🧪 Как провести тест"])
    
    with tab_demo:
        col_main, col_metrics = st.columns([2, 1])
        
        # --- Logic for Continual Prediction ---
        if params["task_type"] == "continual":
            # Scenario logic
            scenario_enum = Scenario(params["scenario"])
            context_len = params["context_length"]
            
            # Simulation
            with st.spinner("Симуляция нейронной траектории..."):
                sim_data = simulate_trajectory_continual(
                    context_length=context_len,
                    scenario=scenario_enum
                )
            
            # Metrics
            layer_curvatures = sim_data["layer_curvatures"]
            straightening = compute_straightening(layer_curvatures)
            
            # --- Visualization ---
            with col_main:
                st.subheader("Нейронная траектория (PCA 3D)")
                fig_traj = plot_trajectory_3d(
                    sim_data["trajectory"], 
                    title=f"Trajectory (Context: {context_len} tokens)"
                )
                st.plotly_chart(fig_traj, width="stretch")
                
                st.subheader("Кривизна по слоям")
                fig_curve = plot_curvature_by_layer(layer_curvatures)
                st.plotly_chart(fig_curve, width="stretch")
                
            with col_metrics:
                st.subheader("Метрики")
                
                # Straightening Score card
                st.metric(
                    label="Straightening Score (S)",
                    value=f"{straightening.straightening_score:.3f}",
                    delta=f"{straightening.straightening_score - 0.2:.2f} vs baseline"
                )
                
                st.markdown("---")
                st.write("**Детали:**")
                st.write(f"- Layer 1 Curvature: `{straightening.layer_1_curvature:.3f}`")
                st.write(f"- Layer 25 Curvature: `{straightening.deep_layer_curvature:.3f}`")
                
                # Complementary Metrics (if available)
                if sim_data.get("complementary_metrics"):
                    comp = sim_data["complementary_metrics"]
                    st.markdown("---")
                    st.write("**Дополнительные метрики:**")
                    st.write(f"- Menger Straightening: `{comp.menger_straightening:.3f}`")
                    st.write(f"- Eff. Dimensionality: `{comp.effective_dimensionality:.2f}`")
                    st.write(f"- Elongation: `{comp.elongation:.3f}`")

        # --- Logic for Structured Prediction ---
        else:
            num_shots = params["num_shots"]
            
            # Simulation
            sim_data = simulate_trajectory_structured(num_shots=num_shots, phase="all")
            
            with col_main:
                st.subheader("Анализ по фазам (Phase Analysis)")
                fig_phase = plot_phase_straightening(sim_data)
                st.plotly_chart(fig_phase, width="stretch")
                
            with col_metrics:
                st.subheader("Интерпретация")
                st.info("""
                **Question Phase:** Резкое падение выпрямления после 1-го примера указывает на смену механизма обработки.
                
                **Transition Phase:** Рост выпрямления показывает, что модель "учится" структуре задачи.
                
                **Answer Phase:** Выпрямление не меняется значимо, что говорит о стабильном механизме генерации ответа.
                """)

    with tab_about:
        render_about_tab()
        
    with tab_test:
        render_how_to_test_tab()

if __name__ == "__main__":
    main()
