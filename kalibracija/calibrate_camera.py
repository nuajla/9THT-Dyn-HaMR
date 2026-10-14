"""
Kalibracija kamere (npr. Raspberry Pi kamera modul) s chessboard vzorcem.

Vse nastavitve so hardkodirane spodaj v razdelku "NASTAVITVE" -
ni potrebe po argumentih iz ukazne vrstice.

Uporaba:
    python calibrate_camera.py
"""

import glob
import os

import cv2
import numpy as np

# ============ NASTAVITVE ============
IMAGES_DIR = "frames"   # mapa s slikami chessboarda
COLS = 7                      # st. notranjih kotov po sirini
ROWS = 6                      # st. notranjih kotov po visini
SQUARE_SIZE_MM = 10.4         # velikost kvadratka v mm
MAX_IMAGES = 0                # 0 = uporabi vse slike, sicer enakomerno vzorci toliko slik
OUTPUT_FILE = "camera_calibration.npz"
# =====================================


def select_subset(image_paths, max_images: int):
    """Enakomerno izbere najvec `max_images` slik iz celotnega seznama.
    Ce je max_images <= 0, uporabi vse slike."""
    if max_images <= 0 or len(image_paths) <= max_images:
        return image_paths

    idx = np.linspace(0, len(image_paths) - 1, max_images, dtype=int)
    idx = sorted(set(idx.tolist()))
    return [image_paths[i] for i in idx]


def calibrate():
    # Priprava "objektnih tock" v realnem svetu (0,0,0), (1,0,0), ... * square_size
    objp = np.zeros((ROWS * COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_MM

    objpoints = []  # 3D tocke v realnem svetu
    imgpoints = []  # 2D tocke na sliki

    all_image_paths = sorted(glob.glob(os.path.join(IMAGES_DIR, "*")))
    if not all_image_paths:
        raise FileNotFoundError(f"Ni najdenih slik v {IMAGES_DIR}")

    image_paths = select_subset(all_image_paths, MAX_IMAGES)
    print(f"Najdenih slik: {len(all_image_paths)}, uporabljenih po vzorceniju: {len(image_paths)}")

    img_size = None
    used = 0

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        img_size = gray.shape[::-1]

        # Poisci notranje kote chessboarda
        found, corners = cv2.findChessboardCorners(
            gray, (COLS, ROWS),
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )

        if found:
            # Fina (subpixel) izboljsava pozicij kotov
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners_refined = cv2.cornerSubPix(
                gray, corners, (11, 11), (-1, -1), criteria
            )
            objpoints.append(objp)
            imgpoints.append(corners_refined)
            used += 1
            print(f"[OK] {os.path.basename(path)}")
        else:
            print(f"[SKIP - vzorec ni najden] {os.path.basename(path)}")

    if used < 5:
        print(f"OPOZORILO: samo {used} uporabnih slik - kalibracija bo netocna. "
              f"Priporoceno vsaj 15-25 slik iz razlicnih kotov/razdalj.")

    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        objpoints, imgpoints, img_size, None, None
    )

    print("\n--- Rezultat kalibracije ---")
    print(f"Uporabljenih slik: {used}")
    print(f"Reprojection error (naj bo < 0.5-1.0 px): {ret:.4f}")
    print("Camera matrix (K):\n", camera_matrix)
    print("Distortion coefficients:\n", dist_coeffs.ravel())

    np.savez(
        OUTPUT_FILE,
        camera_matrix=camera_matrix,
        dist_coeffs=dist_coeffs,
        image_size=img_size,
        reprojection_error=ret,
    )
    print(f"\nShranjeno v {OUTPUT_FILE}")

    return camera_matrix, dist_coeffs, ret


if __name__ == "__main__":
    calibrate()