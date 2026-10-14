"""
Diagnosticno orodje: pogleda strukturo ene .npy/.npz datoteke iz pipeline-a
=============================================================================

Namen
-----
Preden zgradimo skripto za agregacijo baze (`build_database.py`), moramo
tocno vedeti, kaj je znotraj datoteke, ki jo dobite za posamezen video
(starost, spol, healthy/patient, EDSS, casovni zig/fps, ...).

Podpira OBE obliki:
  - .npz -> "arhiv" z vec poimenovanimi polji (npr. hand_positions, metadata, ...)
  - .npy -> ENA sama shranjena spremenljivka (array, ali en objekt/dict,
            ce je bil shranjen z np.save(..., allow_pickle=True))

Uporaba
-------
    python inspect_npz.py "C:\\pot\\do\\datoteke.npy"

POMEMBNO: ce je pot do datoteke z presledki (npr. "Magistrska naloga"),
jo OBVEZNO obdajte z narekovaji - sicer terminal pot razbije na vec
locenih argumentov in skripta ne najde datoteke.
"""

import sys
import numpy as np


def _short_repr(v, max_items: int = 5):
    """Kratek prikaz vrednosti - dolge array/list/dict skrajša, da izpis ostane berljiv."""
    if isinstance(v, np.ndarray):
        if v.size <= max_items:
            return repr(v)
        return f"array(shape={v.shape}, dtype={v.dtype}, prvih {max_items}={v.reshape(-1)[:max_items]} ...)"
    if isinstance(v, (list, tuple)) and len(v) > max_items:
        return f"{type(v).__name__} dolzine {len(v)}, prvih {max_items}={v[:max_items]} ..."
    return repr(v)


def _describe_array(key_label: str, arr: np.ndarray, max_preview_items: int = 8, indent: str = "    "):
    print(f"- {key_label}")
    print(f"{indent}dtype={arr.dtype}, shape={arr.shape}")

    if arr.ndim == 0:
        val = arr.item()
        if isinstance(val, dict):
            print(f"{indent}vrednost: dict")
            print(f"{indent}-> vsebuje dict z ključi: {list(val.keys())}")
            for k, v in val.items():
                print(f"{indent}   - {k!r}: {_short_repr(v)}")
        else:
            print(f"{indent}vrednost: {_short_repr(val)}")
    elif arr.size <= max_preview_items:
        print(f"{indent}vrednost: {arr}")
    else:
        try:
            flat = arr.reshape(-1) if np.issubdtype(arr.dtype, np.number) else None
            if flat is not None:
                print(f"{indent}prvih {min(5, flat.size)} vrednosti: {flat[:5]}")
                print(f"{indent}min={np.nanmin(flat):.4f}, max={np.nanmax(flat):.4f}")
            else:
                print(f"{indent}(nenumericen array, prvih nekaj elementov: {arr.reshape(-1)[:3]})")
        except Exception:
            print(f"{indent}(vsebine ni mogoce prikazati - kompleksen/objektni tip)")
    print()


def inspect_file(path: str, max_preview_items: int = 8):
    print(f"Datoteka: {path}\n")

    if path.lower().endswith(".npz"):
        data = np.load(path, allow_pickle=True)
        print(f"Tip: .npz arhiv, stevilo kljucev: {len(data.files)}\n")
        for key in data.files:
            _describe_array(repr(key), data[key], max_preview_items)

    elif path.lower().endswith(".npy"):
        arr = np.load(path, allow_pickle=True)
        print("Tip: .npy - ena sama shranjena spremenljivka\n")
        _describe_array("(vsebina .npy datoteke)", arr, max_preview_items)

        # Ce gre za pickled objekt, ki je npr. dict ali list dictov (pogosto pri
        # frame-by-frame rezultatih), pokazimo se malo vec strukture.
        if arr.dtype == object:
            obj = arr.item() if arr.ndim == 0 else arr.tolist()
            if isinstance(obj, list) and obj:
                print(f"Vsebuje seznam dolzine {len(obj)}. Prvi element:")
                first = obj[0]
                if isinstance(first, dict):
                    print(f"  dict s kljuci: {list(first.keys())}")
                    for k, v in first.items():
                        print(f"    - {k!r}: {v!r}")
                else:
                    print(f"  {first!r}")

    else:
        print("Opozorilo: pripona ni .npy ali .npz - poskusam vseeno z np.load ...")
        arr = np.load(path, allow_pickle=True)
        _describe_array("(vsebina)", arr, max_preview_items)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Uporaba: python inspect_npz.py "C:\\pot\\do\\datoteke.npy"')
        sys.exit(1)
    if len(sys.argv) > 2:
        # Pot je bila najverjetneje brez narekovajev in jo je terminal
        # razbil na vec argumentov (presledki v imenih map) - zdruzimo nazaj.
        path = " ".join(sys.argv[1:])
        print("Opozorilo: pot je vsebovala presledke in ni bila v narekovajih - "
              "poskušam jo sestaviti nazaj. Za zanesljivo uporabo pot naslednjic "
              'obdajte z narekovaji: python inspect_npz.py "pot z presledki.npy"\n')
    else:
        path = sys.argv[1]
    inspect_file(path)