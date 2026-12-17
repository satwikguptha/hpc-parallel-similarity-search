from pathlib import Path
import re
import subprocess
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="AFLOW Property Predictor + MPI/OpenMP", layout="centered")
st.title("AFLOW Material Property Predictor & HPC Search")

BUNDLE_PATH = Path("artifacts/aflow_property_bundle.joblib")
HPC_BIN = Path("hpc/similarity_search")

if not BUNDLE_PATH.exists():
    st.error("Missing artifacts/aflow_property_bundle.joblib. Save it from your notebook first.")
    st.stop()

bundle = joblib.load(BUNDLE_PATH)
model = bundle["model"]
lat_enc = bundle["lat_encoder"]
elements = bundle["elements"]
el_to_idx = {el: i for i, el in enumerate(elements)}
formula_re = re.compile(bundle.get("formula_re_pattern", r"([A-Z][a-z]?)(\d*)"))


def build_features(compound: str, lattice: str, natoms: float, spacegroup: float):
    counts = {}
    for el, cnt in formula_re.findall(compound.strip()):
        c = int(cnt) if cnt else 1
        counts[el] = counts.get(el, 0) + c

    total = sum(counts.values()) or 1
    chem_vec = np.zeros(len(elements), dtype=np.float32)
    for el, c in counts.items():
        if el in el_to_idx:
            chem_vec[el_to_idx[el]] = c / total

    n_species = float(sum(1 for el in counts if el in el_to_idx))
    lat_val = float(lat_enc.transform([[lattice]])[0, 0])
    base_vec = np.array([natoms, spacegroup, n_species, lat_val], dtype=np.float32)
    return np.concatenate([base_vec, chem_vec]).reshape(1, -1)


compound = st.text_input("Compound Formula", value="Cr1P2Se1")
lattice = st.text_input("Bravais Lattice (relaxed)", value="FCC")
col1, col2 = st.columns(2)
with col1:
    natoms = st.number_input("natoms", min_value=1.0, value=4.0, step=1.0)
with col2:
    spacegroup = st.number_input("spacegroup_relax", min_value=1.0, max_value=230.0, value=225.0, step=1.0)

if st.button("Predict Properties"):
    X_in = build_features(compound, lattice, natoms, spacegroup)
    pred_atom, pred_cell = model.predict(X_in)[0]
    st.success(f"Predicted `volume_atom`: **{pred_atom:.4f}** | Predicted `volume_cell`: **{pred_cell:.4f}**")

    if HPC_BIN.exists():
        cmd = [
            "mpirun",
            "--allow-run-as-root",
            "--oversubscribe",
            "-np",
            "2",
            str(HPC_BIN),
            "1099797",
            "4",
            f"{pred_atom:.4f}",
            f"{pred_cell:.4f}",
            f"{natoms:.1f}",
            f"{spacegroup:.1f}",
        ]
        env = dict(**st.session_state.get("env", {}))
        import os
        run_env = os.environ.copy()
        run_env["OMP_NUM_THREADS"] = "2"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=run_env)
        st.code(proc.stdout.strip() or proc.stderr.strip(), language="text")