"""
10_streamlit_app.py — Interactive Web Dashboard
==================================================
Run this file using Streamlit to launch a beautiful web UI 
for your Quantum DDoS Detection project.

Usage:
    streamlit run 10_streamlit_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import time
from PIL import Image

# Import custom paths
from utils import DATA_DIR, MODELS_DIR, PLOTS_DIR

# --- Configuration ---
st.set_page_config(
    page_title="Quantum vs Classical Cyber Defense",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
    <style>
    .main {background-color: #0e1117;}
    .stButton>button {width: 100%; border-radius: 5px; height: 3em; font-weight: bold;}
    .attack-box {padding: 20px; border-radius: 10px; text-align: center; margin-top: 20px;}
    .safe {background-color: rgba(46, 204, 113, 0.2); border: 2px solid #2ecc71;}
    .danger {background-color: rgba(231, 76, 60, 0.2); border: 2px solid #e74c3c;}
    </style>
""", unsafe_allow_html=True)

# Attack Categories (Multi-Class)
CLASS_NAMES = {
    0: "BENIGN (Normal Traffic) ✅",
    1: "DDoS Attack 🔴",
    2: "DoS Attack (Hulk/Slowloris) 🔴",
    3: "PortScan Reconnaissance 🟡",
    4: "BruteForce Attack 🟠",
    5: "Web Attack (XSS/SQLi) 🟠",
    6: "Other (Botnet/Infiltration) 🟣"
}

# --- Functions ---
@st.cache_data
def load_test_data():
    """Loads the preprocessed test dataset."""
    try:
        d = np.load(os.path.join(DATA_DIR, "multiclass_data.npz"))
        return d["X_test"], d["y_test"]
    except Exception as e:
        return None, None

@st.cache_resource
def load_rf_model():
    """Loads the classical Random Forest multi-class model."""
    try:
        return joblib.load(os.path.join(MODELS_DIR, "mc_random_forest.pkl"))
    except:
        return None

# --- UI Setup ---
st.title("🛡️ Quantum-Classical Network Intrusion Detection")
st.markdown("*A comparative research study analyzing the efficacy of **PyTorch Deep Learning** and **Qiskit Hybrid Quantum Neural Networks** in detecting complex multi-vector cyber attacks.*")
st.divider()

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Control Panel")
    app_mode = st.radio("Select Mode:", ["🔬 Live Prediction Demo", "📊 Research Results & Analytics"])
    
    st.markdown("---")
    st.markdown("### System Architecture")
    st.markdown("✅ **Random Forest (Multi-class)**")
    st.markdown("✅ **Deep Neural Network**")
    st.markdown("✅ **SVM (RBF Kernel)**")
    st.markdown("⚛️ **PyTorch-TorchConnector Hybrid Network**")
    st.markdown("⚛️ **Pure Qiskit VQC**")

# --- Mode 1: Live Prediction ---
if app_mode == "🔬 Live Prediction Demo":
    X_test, y_test = load_test_data()
    model = load_rf_model()
    
    if X_test is None or model is None:
        st.error("Error loading data or model! Ensure you have run Phase 1 and the Multi-class models scripts first.")
        st.stop()

    st.subheader("📡 Intercepted Network Traffic Simulator")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("### Inject Network Packet")
        
        # Select target attack type to simulate
        attack_type = st.selectbox("Select Traffic Type to Simulate:", 
                                   options=list(CLASS_NAMES.keys()), 
                                   format_func=lambda x: CLASS_NAMES[x])
        
        # Get random sample of that type
        indices = np.where(y_test == attack_type)[0]
        if len(indices) > 0:
            sample_idx = np.random.choice(indices)
            packet_data = X_test[sample_idx]
            
            st.code(f"Raw Features Triggered:\n"
                    f"Flow Bytes/s:    {packet_data[0]:.4f}\n"
                    f"Pkt Len Mean:    {packet_data[1]:.4f}\n"
                    f"Flow Duration:   {packet_data[2]:.4f}\n"
                    f"Bwd Pkt Length:  {packet_data[3]:.4f}\n"
                    f"[... 19 more features ...]", language="text")
            
            predict_btn = st.button("🚀 Analyze Packet against Firewall ML")
        else:
            st.warning("No samples of this type found in test set.")
            predict_btn = False

    with col2:
        st.markdown("### Model Classification Output")
        
        if predict_btn:
            with st.spinner("Analyzing packet..."):
                time.sleep(0.5) # Fake slight delay for dramatic effect
                
                # Predict
                prob = model.predict_proba([packet_data])[0]
                prediction = int(np.argmax(prob))
                confidence = prob[prediction] * 100
                
                # Display Results
                st.markdown("#### Initializing Defense Protocols...")
                
                if prediction == 0:
                    st.markdown(f"<div class='attack-box safe'><h3>{CLASS_NAMES[prediction]}</h3>"
                                f"<p>Confidence: {confidence:.2f}%</p></div>", unsafe_allow_html=True)
                else:
                    st.toast("🚨 THREAT DETECTED 🚨")
                    st.markdown(f"<div class='attack-box danger'><h3>{CLASS_NAMES[prediction]}</h3>"
                                f"<p>Confidence: {confidence:.2f}%</p></div>", unsafe_allow_html=True)
                
                # Show probability distribution
                st.markdown("##### Threat Vector Analysis (Probability Distribution)")
                prob_df = pd.DataFrame({
                    "Attack Type": [CLASS_NAMES[i].split("(")[0].strip() for i in range(7)],
                    "Probability (%)": prob * 100
                }).sort_values(by="Probability (%)", ascending=True)
                
                st.bar_chart(prob_df.set_index("Attack Type"), height=250)


# --- Mode 2: Results & Analytics ---
elif app_mode == "📊 Research Results & Analytics":
    st.subheader("📈 Final Project Evaluation")
    
    tab1, tab2, tab3 = st.tabs(["🏆 Performance Comparison", "⚛️ Quantum Analysis", "🧠 Confusion Matrices"])
    
    with tab1:
        st.markdown("### Classical vs Quantum vs Hybrid Comparison")
        try:
            df = pd.read_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"))
            st.dataframe(df.style.highlight_max(subset=['Accuracy', 'F1'], color='lightgreen', axis=0), use_container_width=True)
        except Exception as e:
            st.warning("Comparison CSV not generated yet.")
            
        try:
            st.image(os.path.join(PLOTS_DIR, "metrics_comparison.png"), caption="Performance Metrics Comparison")
        except: pass
            
    with tab2:
        st.markdown("### IBM Quantum VQC vs PyTorch Hybrid")
        st.markdown("""
        **Pure VQC Model:** Encodes all 8 PCA features directly into RX/RY/RZ angles on an 8-qubit entangled circuit. Best suited for current physical NISQ devices like IBM Torino.
        
        **Hybrid Network:** Passes data through classical layers, evaluates gradients analytically using the Parameter-Shift rule, and pipes expectation values into PyTorch.
        """)
        try:
            st.image(os.path.join(PLOTS_DIR, "quantum_vs_classical.png"), width=700)
        except: pass
        
    with tab3:
        st.markdown("### Threat Classification Confusion Matrices")
        try:
            st.image(os.path.join(PLOTS_DIR, "confusion_matrices_comparison.png"), use_column_width=True)
        except:
            st.info("Run `python 06_evaluation.py` to generate matrices.")

# Footer
st.markdown("---")
st.markdown("👨‍💻 *Developed using Python 3 | PyTorch | Qiskit | IBM Quantum Platform*")
