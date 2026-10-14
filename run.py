# run.py
from compute_all_features import batch_process

#batch_process(
#    npz_dir=r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\Referencne krivulje\npz zdravih oseb",
#   output_csv=r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\Referencne krivulje\features_healthy.csv",
 #   mano_dir=r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\mano",
  #  fps=40.027,
   # verbose=True,
    #strict_hand_qc=True,
#)

# bolni


batch_process(
    npz_dir=r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz",
    output_csv=r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_patients.csv",
    mano_dir=r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\mano",
    fps=25.0,
    verbose=True,
    strict_hand_qc=True,
)