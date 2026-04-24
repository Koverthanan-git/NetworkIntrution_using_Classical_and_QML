# DDoS Attack Detection: Classical vs Quantum Machine Learning

## Abstract

This research presents a comparative study of classical and quantum machine learning
approaches for real-time DDoS (Distributed Denial of Service) attack detection using
the CICIDS2017 dataset. Five models are evaluated:

| # | Model | Type |
|---|-------|------|
| 1 | Random Forest | Classical |
| 2 | SVM (RBF kernel) | Classical |
| 3 | Deep Neural Network | Classical |
| 4 | Variational Quantum Classifier (VQC) | Quantum |
| 5 | Hybrid Quantum-Classical Network | Hybrid |

## Project Structure

```
ddos_project/
├── data/                          # Place CICIDS2017 CSVs here
├── models/                        # Saved trained models
├── results/                       # Metrics JSON + comparison CSV
│   └── plots/                     # All generated visualizations
├── 01_preprocessing.py            # Data loading, cleaning, splitting
├── 02_eda.py                      # Exploratory data analysis
├── 03_classical_models.py         # RF, SVM, DNN training
├── 04_quantum_vqc.py              # Pure Variational Quantum Classifier
├── 05_hybrid_model.py             # Hybrid quantum-classical model
├── 06_evaluation.py               # Comprehensive comparison
├── 07_visualization.py            # Publication-quality plots
├── utils.py                       # Shared utilities & constants
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## Setup

### 1. Install Dependencies

```bash
# Using the existing virtual environment
source h/bin/activate

# Install required packages
pip install scikit-learn torch joblib scipy
pip install qiskit-machine-learning qiskit-algorithms
```

### 2. Place Dataset

Download the [CICIDS2017 dataset](https://www.unb.ca/cic/datasets/ids-2017.html)
and place the CSV files in the `data/` directory. At minimum, you need:

- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` (DDoS attacks)

## How to Run

Execute scripts in order:

```bash
cd ddos_project

# Step 1: Preprocess data
python 01_preprocessing.py

# Step 2: Explore data (generates plots)
python 02_eda.py

# Step 3: Train classical models
python 03_classical_models.py

# Step 4: Train quantum VQC (takes ~30-60 min)
python 04_quantum_vqc.py

# Step 5: Train hybrid model (takes ~30-60 min)
python 05_hybrid_model.py

# Step 6: Compare all models
python 06_evaluation.py

# Step 7: Generate final visualizations
python 07_visualization.py
```

## Features Used (23)

| # | Feature | Category |
|---|---------|----------|
| 1 | Flow Duration | Temporal |
| 2 | Total Fwd Packets | Volume |
| 3 | Total Backward Packets | Volume |
| 4 | Total Length of Fwd Packets | Volume |
| 5 | Total Length of Bwd Packets | Volume |
| 6 | Fwd Packet Length Max | Packet Size |
| 7 | Fwd Packet Length Mean | Packet Size |
| 8 | Fwd Packet Length Std | Packet Size |
| 9 | Bwd Packet Length Max | Packet Size |
| 10 | Bwd Packet Length Mean | Packet Size |
| 11 | Bwd Packet Length Std | Packet Size |
| 12 | Flow Bytes/s | Rate |
| 13 | Flow Packets/s | Rate |
| 14 | Flow IAT Mean | Timing |
| 15 | Flow IAT Std | Timing |
| 16 | Flow IAT Max | Timing |
| 17 | Flow IAT Min | Timing |
| 18 | Fwd IAT Total | Timing |
| 19 | Fwd IAT Mean | Timing |
| 20 | Fwd PSH Flags | Protocol |
| 21 | Average Packet Size | Packet Size |
| 22 | Init_Win_bytes_forward | TCP Window |
| 23 | Init_Win_bytes_backward | TCP Window |

## Quantum Circuit Design

- **Qubits**: 8 (PCA-reduced from 23 features)
- **Feature Encoding**: ZZFeatureMap (angle encoding + ZZ entanglement)
- **Ansatz**: RealAmplitudes with 3 repetition layers
- **Optimizer**: COBYLA (150 iterations)
- **Measurement**: Parity-based classification

## Expected Results

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Random Forest | ~95-97% | ~0.95-0.97 |
| SVM (RBF) | ~94-96% | ~0.94-0.96 |
| Deep NN | ~96-98% | ~0.96-0.98 |
| VQC | ~85-92% | ~0.85-0.92 |
| Hybrid QC | ~90-95% | ~0.90-0.95 |

*Note: Quantum models use smaller training subsets (500-1500 samples) due to
simulation overhead, which affects their accuracy compared to classical models
trained on the full dataset.*

## Technologies

- **Python 3.13+**
- **Qiskit 2.x** + Qiskit Aer (quantum simulation)
- **PyTorch** (Deep Neural Network)
- **scikit-learn** (Random Forest, SVM, preprocessing)
- **Matplotlib / Seaborn** (visualization)
