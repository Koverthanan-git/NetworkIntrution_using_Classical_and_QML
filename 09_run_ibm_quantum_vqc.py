"""
09_run_ibm_quantum_vqc.py — Run VQC on True IBM Quantum Hardware/Cloud
========================================================================
This script loads the pre-trained Pure VQC model from your local computer,
takes a single real network traffic sample (DDoS or Normal), and sends the
quantum classification circuit to IBM's quantum servers over the internet
using your API key to get the result.

Usage:
    python 09_run_ibm_quantum_vqc.py
"""

import os, time
import numpy as np
import joblib

from qiskit import QuantumCircuit
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler

from utils import DATA_DIR, MODELS_DIR

# --- 1. IBM Quantum Credentials ---
# Note: Using the credentials from your Superdense Coding notebook
IBM_API_KEY = "Owb-1dmNKuJ7fwWqwbYBD5ko2CSmOVv189aPPOLanR4g"
IBM_INSTANCE = "crn:v1:bluemix:public:quantum-computing:us-east:a/db9220ad26934e9dae8dddf1ee10e0d3:62f4e701-c01c-4159-a5a7-5c667e92406c::"

def main():
    print("=" * 70)
    print("  🚀 RUNNING DDOS QUANTUM CLASSIFIER ON IBM QUANTUM CLOUD")
    print("=" * 70)

    # --- 2. Load Local Trained Data & Weights ---
    print("\n[1/5] Loading Pre-Trained VQC from local storage...")
    try:
        pca     = joblib.load(os.path.join(MODELS_DIR, "vqc_pca.pkl"))
        weights = np.load(os.path.join(MODELS_DIR, "vqc_weights.npy"))
        
        # Load a few test samples from the binary dataset
        d = np.load(os.path.join(DATA_DIR, "processed_data.npz"))
        X_test, y_test = d["X_test"], d["y_test"]
    except Exception as e:
        print(f"Error loading files. Ensure 04_quantum_vqc.py has been run. {e}")
        return

    # Pick exactly 1 DDoS attack sample to test
    ddos_indices = np.where(y_test == 1)[0]
    sample_idx = ddos_indices[0]
    raw_sample = X_test[sample_idx:sample_idx+1]
    
    # Compress the sample from 23 features → 8 features for the qubits
    compressed_sample = pca.transform(raw_sample)[0]
    print(f"  ✓ Picked 1 Sample. True Label: DDoS Attack")
    print(f"  ✓ Compressed Data (8 features): {compressed_sample.round(2)}")

    # --- 3. Build the Circuit & Bind the Learned Weights ---
    print("\n[2/5] Building Quantum Circuit loaded with our AI's brain...")
    num_qubits = 8
    feature_map = ZZFeatureMap(feature_dimension=num_qubits, reps=1)
    ansatz = RealAmplitudes(num_qubits=num_qubits, reps=3)
    
    # Create the circuit: encode data -> entangle/rotate
    qc = QuantumCircuit(num_qubits)
    qc.compose(feature_map, inplace=True)
    qc.compose(ansatz, inplace=True)
    qc.measure_all()
    
    # Bind the specific classical data (our network packet) and the AI weights
    param_dict = {}
    for i, p in enumerate(feature_map.parameters):
        param_dict[p] = compressed_sample[i]
    for i, p in enumerate(ansatz.parameters):
        param_dict[p] = weights[i]
        
    bound_qc = qc.assign_parameters(param_dict)
    print("  ✓ Circuit created and parameters locked in.")

    # --- 4. Connect to IBM ---
    print("\n[3/5] Connecting to IBM Quantum Cloud via API...")
    try:
        service = QiskitRuntimeService(
            channel="ibm_quantum_platform",
            token=IBM_API_KEY,
            instance=IBM_INSTANCE
        )
    except Exception as e:
        print(f"  ❌ Failed to connect to IBM: {e}")
        return

    # We will grab the least busy PHYSICAL IBM Quantum Computer!
    # (Just like you did in your superdense coding notebook)
    backend = service.least_busy(operational=True, simulator=False)
    print(f"  ✓ Connected! Using IBM Real Quantum Backend: {backend.name}")

    # --- 5. Run the Circuit on IBM ---
    print("\n[4/5] Transpiling to IBM Hardware format...")
    pm = generate_preset_pass_manager(backend=backend, optimization_level=1)
    isa_qc = pm.run(bound_qc)
    
    print("  ✓ Sending Circuit over the internet to IBM Server...")
    sampler = Sampler(mode=backend)
    
    # Run the circuit 1024 times (Shots) to get the probability distribution
    job = sampler.run([isa_qc], shots=1024)
    print(f"  ✓ Job Submitted! Job ID: {job.job_id()}")
    
    print("  Current Status: Waiting in IBM Queue (this may take a minute)...")
    result = job.result()
    
    # --- 6. Read Results ---
    print("\n[5/5] IBM Quantum Server Responded!")
    counts = result[0].data.meas.get_counts()
    
    # Determine classification: 
    # The output is an 8-bit string (e.g., "10110010").
    # We find the probability of Odd vs Even parity (this is how our VQC classifies binary data).
    count_0_benign = 0
    count_1_ddos = 0
    
    for bitstring, count in counts.items():
        # Count the number of "1"s in the output string
        num_ones = bitstring.count('1')
        if num_ones % 2 == 0:  # Even parity -> Normal
            count_0_benign += count
        else:                  # Odd parity -> DDoS
            count_1_ddos += count
            
    prob_ddos = count_1_ddos / 1024.0
    prob_normal = count_0_benign / 1024.0
    
    print(f"\n  Final IBM Measurements (1024 shots):")
    print(f"    - Votes for Normal : {count_0_benign} ({prob_normal*100:.1f}%)")
    print(f"    - Votes for DDoS   : {count_1_ddos} ({prob_ddos*100:.1f}%)")
    
    print("\n  CONCLUSION:")
    if prob_ddos > 0.5:
        print("  🔴 IBM QUANTUM CIRCUIT DETECTED A CYBER ATTACK! (Matches True Label)")
    else:
        print("  ✅ IBM QUANTUM CIRCUIT CLASSIFIED AS NORMAL TRAFFIC.")
        
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()
