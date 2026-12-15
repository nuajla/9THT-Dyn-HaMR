# run.py
from compute_all_features import batch_process
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent


#batch_process(
#    npz_dir=str(ROOT / "Referencne krivulje/npz zdravih oseb"),
#   output_csv=str(ROOT / "Referencne krivulje/features_healthy.csv"),
 #   mano_dir=str(ROOT / "mano"),
  #  fps=40.027,
   # verbose=True,
    #strict_hand_qc=True,
#)

# bolni


batch_process(
    npz_dir=str(ROOT / "reconstructed_npz"),
    output_csv=str(ROOT / "outputs/features_patients.csv"),
    mano_dir=str(ROOT / "mano"),
    fps=25.0,
    verbose=True,
    strict_hand_qc=True,
)