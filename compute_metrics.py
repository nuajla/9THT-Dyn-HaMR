"""
compute_metrics.py
==================
Batch kinematic feature extraction from Dyn-HaMR .npz files.

Usage
-----
    python compute_metrics.py \
        --input-dir data/reconstructed_npz \
        --output-dir outputs/analysis \
        --mano-dir path/to/mano/models

Optional
--------
    --hand      left | right | auto   (default: auto)
    --fps       float                 (default: 25)
    --pattern   str                   (default: *.npz)
    --batch-size int                  (default: 100)
"""

import argparse
import sys
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent


MANO_DIR  = str(ROOT / "mano")

sys.path.insert(0, str(Path(__file__).parent))
from compute_all_features import batch_process


def parse_args():
    parser = argparse.ArgumentParser(
        description='Extract kinematic features from Dyn-HaMR .npz files.'
    )
    parser.add_argument('--input-dir',  required=True,  type=Path)
    parser.add_argument('--output-dir', required=True,  type=Path)
    parser.add_argument('--mano-dir',   default=MANO_DIR,  type=Path,
                        help='Directory containing MANO_RIGHT.pkl and MANO_LEFT.pkl')
    parser.add_argument('--hand',       default='auto',
                        choices=['left', 'right', 'auto'])
    parser.add_argument('--fps',        default=25.0,   type=float)
    parser.add_argument('--pattern',    default='*.npz')
    parser.add_argument('--batch-size', default=100,    type=int)
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.input_dir.exists():
        print(f"ERROR: Input directory not found: {args.input_dir}")
        sys.exit(1)

    if not args.mano_dir.exists():
        print(f"ERROR: MANO directory not found: {args.mano_dir}")
        sys.exit(1)

    active_hand = None if args.hand == 'auto' else args.hand
    output_csv  = args.output_dir / 'features.csv'

    print(f"Input dir  : {args.input_dir}")
    print(f"Output CSV : {output_csv}")
    print(f"MANO dir   : {args.mano_dir}")
    print(f"Hand       : {args.hand}")
    print(f"FPS        : {args.fps}")
    print()

    df = batch_process(
        npz_dir      = args.input_dir,
        output_csv   = output_csv,
        mano_dir     = args.mano_dir,
        fps          = args.fps,
        active_hand  = active_hand,
        file_pattern = args.pattern,
        batch_size   = args.batch_size,
        verbose      = True,
    )

    print(f"\nDone. {len(df)} recordings, {len(df.columns)} features each.")


if __name__ == '__main__':
    main()