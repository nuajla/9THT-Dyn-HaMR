r"""
GAMLSS normativno modeliranje casa izvedbe 9-HPT
==================================================

Namen
-----
1. Iz platformnega `ExamTestData-2026-07-10.csv` prebere `duration`,
   testirano roko in dominantnost izvedbe.
2. Podatke poveze z metapodatki o osebah (starost, spol ...) preko ID-ja,
   ki je vsebovan v imenu videa (npr. `examtest-video-65-...` -> ID 65).
3. Za `duration` zgradi starostno-odvisen normativni model
   (GAMLSS) LOCENO za dominantno in nedominantno roko, izkljucno na
   podlagi vasih zdravih oseb.
4. Sele na koncu, izkljucno za VIZUALNO primerjavo, nariše zraven ze
   objavljene norme (Wang et al., 2015, J Hand Ther) - te NISO del
   fit-a, samo referencna krivulja na istem grafu.

Uporaba
-------
1. Uredite `OUTPUT_DIR` spodaj (in po potrebi imeni datotek v
   `if __name__ == "__main__":` na dnu).
2. Poženite: `python gamlss_normative.py`
3. Izhod (v OUTPUT_DIR):
   - 9hpt_merged.csv                       - zdruzeni vhodni podatki
   - 9hpt_patient_hand_averages.csv         - povprecje poskusov po osebi in roki
   - 9hpt_centile_curves_{hand}.csv        - normativne centilne krivulje
   - 9hpt_normative_{hand}.png             - graf s primerjavo z literaturo
   - 9hpt_subject_percentiles_{hand}.csv   - percentil/z-vrednost za vsako osebo

OPOMBA O MAJHNIH VZORCIH
-------------------------
`fit_gamlss_normative()` je prilagojena tako, da SAMA zmanjša
kompleksnost zlepka (stopnjo/n_knots), ce je stevilo RAZLICNIH
starosti v podatkih premajhno za zahtevano stevilo parametrov -
to je bil vzrok napake "Matrix is not invertible.": za kubicen
zlepek (degree=3) z 6 vozlisci + intercept potrebujete vsaj ~8
razlicnih starostnih vrednosti, sicer je design matrika ranga
manjsega od stevila parametrov in je ni mogoce invertirati.
Funkcija zdaj izpise, katero (nizjo) kompleksnost je dejansko
uporabila, da veste, kako "gladek" je model glede na velikost
vzorca ki ga imate.

OPOMBA O POTEH (Windows)
--------------------------
Vse izhodne poti gredo prek `pathlib.Path` (glej OUTPUT_DIR spodaj),
zato ni vec tveganja za "SyntaxError: unicodeescape" - to se zgodi,
ce Windows pot (npr. "...\\Uporabnik...") napišete v NAVADEN Python
niz brez `r` spredaj, ker Python `\U` razume kot zacetek posebnega
unicode escape zaporedja. Ce boste kdaj sami dodajali nove poti v
kodo, jih VEDNO pisite kot `r"C:\pot\..."` (z `r` pred narekovaji)
ali gradite prek `Path(...)` / `OUTPUT_DIR / "ime.csv"`, nikoli kot
navaden `f"...{OUTPUT_DIR}\ime.csv"` niz.
"""

from __future__ import annotations

import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import SplineTransformer

from ondil.estimators import OnlineDistributionalRegression
from ondil.distributions import LogNormal

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------
# 0) Nastavitve
# ---------------------------------------------------------------

# Pravi cas testa, ki ga platforma poda v stolpcu `duration` (sekunde).
# Stari `hand_test_duration_s` in prejsnji `npy_time_span_s` se ne uporabljata.
VALUE_COL = "duration"

# Mapa, kamor se shranijo VSI izhodi (merged CSV, krivulje, grafi, percentili)
# IN kjer privzeto isce vhodne CSV-je (glej main spodaj). Path sam poskrbi
# za pravilno sestavljanje poti - ni vec potrebe po rocnem "r" pred nizom.
OUTPUT_DIR = ROOT / "Referencne krivulje"

# Fiziolosko verjetna meja za skupni cas izvedbe 9-HPT (v sekundah).
# Cilj: ujeti OCITNE artefakte/napake pri zaznavi zacetka-konca trial-a
# (npr. 1-2 sekundi je fizicno nemogoce za 9 zebljickov), NE pa
# omejevati prave variabilnosti (zato spodnja meja precej pod
# najhitrejsim casom v literaturi - Wang et al. 2015 - ki je ~17s).
MIN_PLAUSIBLE_DURATION_S = 10.0
MAX_PLAUSIBLE_DURATION_S = 120.0

# Mapiranje kratic dominantne roke iz metadata CSV-ja ("R"/"L") na
# Polni imeni rok za kontrolo skladnosti z metapodatki.
HAND_MAP = {"R": "right", "L": "left"}

# V ExamTestData.raw_data je exam_step=0 izvedba z dominantno roko,
# exam_step=1 pa izvedba z nedominantno roko.
EXAM_STEP_HAND_GROUP = {0: "dominant", 1: "non_dominant"}


# ---------------------------------------------------------------
# 1) Referencne norme iz literature (Wang et al., 2015, J Hand Ther,
#    Tabela 2 in 3) - povprecni cas izvedbe (s) po starostni skupini,
#    dominantna roka. Uporabljeno IZKLJUCNO za vizualno primerjavo z
#    vašim GAMLSS modelom, ne za fit.
#    Starostne skupine 18-29 ... 70-85 so predstavljene s sredino
#    intervala (npr. 18-29 -> 23.5).
# ---------------------------------------------------------------
LITERATURE_NORMS = pd.DataFrame(
    {
        "age_mid": [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                    23.5, 34.5, 44.5, 54.5, 64.5, 77.5],
        "male_dominant": [50.8, 38.8, 31.5, 27.4, 25.4, 24.1, 22.0, 22.0,
                           21.5, 20.4, 20.5, 20.5, 20.4, 19.6, 19.4,
                           18.9, 19.5, 20.3, 20.8, 22.8, 24.9],
        "female_dominant": [45.1, 37.1, 32.1, 26.4, 24.5, 22.7, 21.8, 20.7,
                             20.3, 20.0, 19.8, 19.4, 19.5, 18.5, 18.8,
                             18.4, 18.2, 18.7, 19.3, 20.4, 22.6],
        "male_non_dominant": [58.0, 44.2, 35.9, 31.4, 27.8, 26.5, 24.4, 23.9,
                               22.7, 21.7, 21.7, 21.8, 21.7, 20.6, 20.4,
                               19.6, 20.3, 21.1, 21.6, 23.1, 26.5],
        "female_non_dominant": [52.3, 43.1, 37.2, 29.4, 26.9, 25.7, 23.7, 22.9,
                                 22.4, 21.9, 21.4, 21.0, 20.8, 19.9, 19.8,
                                 20.0, 19.8, 20.0, 20.2, 22.2, 24.7],
    }
)


# ---------------------------------------------------------------
# 2) Zdruzevanje platformnih casov z metapodatki
# ---------------------------------------------------------------
def extract_exam_id(filename: str) -> int:
    """Iz imena videa izlusci ID seje - PRVO stevilko takoj za 'examtest-video-'.

    Primer: 'examtest-video-65-1-0-148_000300_world_results' -> 65
    (65 = ID seje, ki se ujema z `id` v metadata CSV-ju; ostala stevila
    v imenu - 1, 0, 148 - so nekaj drugega, NE ID-ja seje, npr. indeks
    koraka/roke in zaporedna stevilka datoteke).
    """
    match = re.search(r"^examtest-video-(\d+)-", filename)
    if match is None:
        raise ValueError(f"Ne najdem ID-ja v imenu datoteke: {filename!r}")
    return int(match.group(1))


def load_and_merge(metadata_csv: str, exam_test_data_csv: str) -> pd.DataFrame:
    """Zdruzi platformne case testa in metapodatke o osebah.

    - `raw_data.exam_id` se poveze neposredno z `healthy_patients.id`.
      Stolpec `patient` pri tem predstavlja identifikator dejanske osebe.
    - Platformni `duration` je v sekundah in se uporabi neposredno;
      neveljavni (`valid != 1`) poskusi ostanejo v merged CSV-ju, vendar
      imajo `duration = NaN`.
    - Testirana roka (`R`/`L`) in dominantnost izvedbe se prebereta iz
      `raw_data.hand` oziroma `raw_data.exam_step`.
    - Zdruzi se z `id` v metadata CSV-ju (ze int, brez potrebe po pretvorbi).
    - Kinematicni `features_healthy.csv` se ne nalaga in ne uporablja.
    - Doda `group = 'healthy'`, saj je to healthy_patients.csv.
    """
    metadata = pd.read_csv(metadata_csv)
    exam_data = pd.read_csv(exam_test_data_csv)

    required_time_columns = {
        "id", "video_0", "duration", "valid", "invalid_reason", "raw_data"
    }
    missing_time_columns = required_time_columns - set(exam_data.columns)
    if missing_time_columns:
        raise ValueError(
            f"V ExamTestData CSV manjkajo stolpci: {sorted(missing_time_columns)}"
        )

    exam_data = exam_data.copy()
    exam_data["file"] = (
        exam_data["video_0"]
        .astype(str)
        .str.replace("\\", "/", regex=False)
        .str.rsplit("/", n=1).str[-1]
        .str.replace(r"\.h264$", "", regex=True)
    )
    exam_data["duration"] = pd.to_numeric(exam_data["duration"], errors="coerce")
    exam_data["platform_valid"] = pd.to_numeric(
        exam_data["valid"], errors="coerce"
    )
    exam_data["duration"] = exam_data["duration"].where(
        exam_data["platform_valid"] == 1
    )

    try:
        raw_data = exam_data["raw_data"].apply(json.loads)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Neveljaven JSON v stolpcu ExamTestData.raw_data: {exc}") from exc

    exam_data["tested_hand_code"] = raw_data.map(lambda value: value.get("hand"))
    exam_data["tested_hand"] = exam_data["tested_hand_code"].map(HAND_MAP)
    exam_data["exam_id"] = pd.to_numeric(
        raw_data.map(lambda value: value.get("exam_id")), errors="coerce"
    )
    exam_data["platform_exam_step"] = pd.to_numeric(
        raw_data.map(lambda value: value.get("exam_step")), errors="coerce"
    )
    exam_data["hand"] = exam_data["platform_exam_step"].map(EXAM_STEP_HAND_GROUP)

    invalid_id = exam_data["exam_id"].isna()
    invalid_hand = exam_data["tested_hand"].isna()
    invalid_step = exam_data["hand"].isna()
    if invalid_id.any() or invalid_hand.any() or invalid_step.any():
        bad_ids = sorted(
            exam_data.loc[invalid_id | invalid_hand | invalid_step, "id"].tolist()
        )
        raise ValueError(
            "V ExamTestData.raw_data manjka veljaven exam_id, roka (R/L) "
            f"ali exam_step (0/1) za ID-je: {bad_ids}"
        )

    exam_data["exam_id"] = exam_data["exam_id"].astype(int)
    exam_data["video_exam_id"] = exam_data["file"].apply(extract_exam_id)
    id_mismatch = exam_data["exam_id"].ne(exam_data["video_exam_id"])
    if id_mismatch.any():
        bad_ids = exam_data.loc[
            id_mismatch, ["id", "exam_id", "video_exam_id"]
        ]
        raise ValueError(
            "ExamTestData.raw_data.exam_id se ne ujema z ID-jem v imenu videa:\n"
            + bad_ids.to_string(index=False)
        )

    exam_data = exam_data.rename(columns={
        "id": "exam_test_data_id",
        "invalid_reason": "platform_invalid_reason",
    })

    if exam_data["file"].duplicated().any():
        duplicates = exam_data.loc[exam_data["file"].duplicated(False), "file"]
        raise ValueError(
            "Podvojena imena posnetkov v ExamTestData CSV:\n"
            + duplicates.to_string(index=False)
        )

    missing_times = exam_data[exam_data["duration"].isna()]
    if not missing_times.empty:
        print(
            f"OPOZORILO: {len(missing_times)} vrstic nima veljavnega platformnega "
            "casa (manjkajoc zapis ali valid=0) in ne bodo uporabljene v modelu:"
        )
        print(missing_times[[
            "file", "platform_valid", "platform_invalid_reason"
        ]].to_string(index=False))
    else:
        print(
            f"Vseh {len(exam_data)} platformnih meritev ima veljaven cas."
        )

    required_metadata_columns = {"id", "patient", "age", "gender"}
    missing_metadata_columns = required_metadata_columns - set(metadata.columns)
    if missing_metadata_columns:
        raise ValueError(
            "V healthy_patients.csv manjkajo stolpci: "
            f"{sorted(missing_metadata_columns)}"
        )

    metadata = metadata[["id", "patient", "age", "gender"]].copy()
    metadata["id"] = pd.to_numeric(metadata["id"], errors="raise").astype(int)

    merged = pd.merge(
        exam_data, metadata,
        left_on="exam_id", right_on="id",
        how="left",
        suffixes=("", "_meta"),
        validate="many_to_one",  # pade, ce je id v metadata podvojen
    )

    # preveri neujemanja PRED nadaljno obdelavo
    missing = merged[merged["age"].isna()]
    if not missing.empty:
        missing_ids = sorted(missing["exam_id"].unique().tolist())
        print(f"OPOZORILO: {len(missing)} vrstic brez matcha v metadata. "
              f"healthy_patients.id brez metapodatkov: {missing_ids}")

    merged["group"] = "healthy"

    return merged


def flag_implausible_durations(df: pd.DataFrame, value_col: str,
                                min_s: float = MIN_PLAUSIBLE_DURATION_S,
                                max_s: float = MAX_PLAUSIBLE_DURATION_S) -> pd.DataFrame:
    """Oznaci (NE ŠE izlusci) vrstice s fiziolosko nemogocim casom izvedbe.

    Doda stolpec `plausible` (True/False). Uporabno za GAMLSS fit (kjer
    take vrstice IZKLJUCUJEMO), obenem pa jih ohranimo v `9hpt_merged.csv`,
    da jih lahko sami preverite (kateri video/exam_id je to in zakaj).

    Tipicen vzrok: napaka pri zaznavi zacetka/konca trial-a (npr. prehiter
    "konec" - dotik ni pravi zadnji peg, ali prekinjen/ponovljen posnetek,
    ki je vseeno ostal zabeležen). Vrednosti pod ~10s so za 9-HPT fizicno
    nemogoce (primerjajte z najhitrejsim casom v Wang et al. 2015: ~17s).
    """
    df = df.copy()
    has_value = df[value_col].notna()
    df["plausible"] = has_value & df[value_col].between(min_s, max_s)

    n_missing = int((~has_value).sum())
    if n_missing:
        print(
            f"OPOZORILO: {n_missing} meritev nima veljavnega `{value_col}` in "
            "bodo IZKLJUCENE iz GAMLSS fita."
        )

    bad_mask = has_value & ~df[value_col].between(min_s, max_s)
    n_bad = int(bad_mask.sum())
    if n_bad > 0:
        bad = df[bad_mask]
        bad_summary = bad[["exam_id", "patient", "hand", value_col]].sort_values(value_col)
        print(f"OPOZORILO: {n_bad} od {len(df)} meritev je izven fiziolosko "
              f"verjetnega obmocja ({min_s}-{max_s}s) in bodo IZKLJUCENE iz "
              f"GAMLSS fita (ostanejo pa v 9hpt_merged.csv za pregled):")
        print(bad_summary.to_string(index=False))
        print("Preverite te exam_id/video posnetke - najverjetneje gre za "
              "napako pri zaznavi zacetka/konca trial-a v pipeline-u, ne za "
              "prave (tako hitre/pocasne) izvedbe testa.")

    return df


def average_trials_per_patient_hand(df: pd.DataFrame,
                                    value_col: str) -> pd.DataFrame:
    """Povpreci vse veljavne poskuse iste osebe posebej za desno/levo roko."""
    required = {
        "patient", "age", "gender", "tested_hand_code", "tested_hand",
        "hand", "exam_id", "exam_test_data_id", value_col, "plausible",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Za povprecenje poskusov manjkajo stolpci: {sorted(missing)}"
        )

    valid = df[df["plausible"]].dropna(
        subset=["patient", "age", "gender", "tested_hand_code", "hand", value_col]
    ).copy()
    if valid.empty:
        raise ValueError("Ni veljavnih meritev za povprecenje po osebi in roki.")

    consistency = valid.groupby(["patient", "tested_hand_code"])[
        ["age", "gender", "tested_hand", "hand"]
    ].nunique(dropna=False)
    inconsistent = consistency.gt(1).any(axis=1)
    if inconsistent.any():
        raise ValueError(
            "Neskladni podatki znotraj iste kombinacije patient + roka:\n"
            + consistency.loc[inconsistent].to_string()
        )

    averaged = valid.groupby(
        ["patient", "tested_hand_code", "tested_hand", "hand"],
        as_index=False,
    ).agg(**{
        "age": ("age", "first"),
        "gender": ("gender", "first"),
        value_col: (value_col, "mean"),
        "n_attempts": (value_col, "size"),
        "duration_sd": (value_col, "std"),
        "duration_min": (value_col, "min"),
        "duration_max": (value_col, "max"),
        "exam_ids": ("exam_id", lambda values: ",".join(
            map(str, sorted(set(values.astype(int))))
        )),
        "exam_test_data_ids": ("exam_test_data_id", lambda values: ",".join(
            map(str, sorted(set(values.astype(int))))
        )),
    })

    averaged["patient"] = averaged["patient"].astype(int)
    averaged["group"] = "healthy"
    averaged["plausible"] = True
    return averaged.sort_values(["patient", "tested_hand_code"]).reset_index(drop=True)


# ---------------------------------------------------------------
# 3) GAMLSS fit (starost -> porazdelitev znacilnice)
# ---------------------------------------------------------------
def _adaptive_spline_complexity(n_unique_ages: int, n_knots: int, degree: int) -> tuple[int, int]:
    """Zmanjsa (n_knots, degree) glede na stevilo razlicnih starosti - iz DVEH razlogov:

    1. INVERTIBILNOST: design matrika ima (n_knots + degree - 1) stolpcev
       zlepka + 1 stolpec za intercept. Ce je to vec kot stevilo RAZLICNIH
       starosti v podatkih, matrika ni invertibilna ("Matrix is not
       invertible.") - ne glede na stevilo VSEH vrstic (ponovljene
       starosti ne dodajo novih stopinj prostosti).

    2. "VIJUGANJE" (wiggle/overfitting): tudi ce je matrika INVERTIBILNA,
       lahko zlepek z majhnim, v skupke zdruzenim vzorcem (npr. zdrave
       osebe pri starosti 24,27,30,36,44,48,56 z vrzelmi vmes) med
       skupki "zaniha" gor-dol brez pravega razloga. To NI napaka v
       smislu crasha, ampak tiho prekomerno prilagajanje sumu.

       Prvi popravek (samo omejitev STOPNJE) se je izkazal za
       nezadostnega - tudi degree=2 z n_knots=6 se je vijugalo, ker je
       stevilo VOZLISC (n_knots) tisto, ki najbolj neposredno doloca,
       koliko lokalnih "upogibov" lahko zlepek naredi (vsako vozlisce
       = ena moznost za lokalni upogib). Zato zdaj omejujemo OBOJE,
       n_knots ŠE STROŽE kot degree:

         - < 15 razlicnih starosti  -> najvec linearno (degree<=1),
                                        najvec 2 vozlisci
         - < 40 razlicnih starosti  -> najvec kvadratno (degree<=2),
                                        najvec 3 vozlisca
         - >=40 razlicnih starosti  -> polna kompleksnost (degree<=3,
                                        do zahtevanih n_knots)

       Preverjeno na simuliranih podatkih s podobno "skupkovno"
       strukturo starosti kot pri realnih pilotnih meritvah - ta
       nastavitev je dala gladko (0-1 sprememb smeri) mediano, medtem
       ko je samo omejevanje stopnje (brez omejitve n_knots) se vedno
       dalo vidno valovito krivuljo.
    """
    if n_unique_ages < 3:
        raise ValueError(
            f"Premalo razlicnih starosti v podatkih ({n_unique_ages}) za "
            "GAMLSS model - potrebne so vsaj 3 razlicne starosti."
        )

    if n_unique_ages < 15:
        degree_cap, knots_cap = 1, 2
    elif n_unique_ages < 40:
        degree_cap, knots_cap = 2, 3
    else:
        degree_cap, knots_cap = 3, 6

    eff_degree = max(1, min(degree, degree_cap))
    # Znizujemo stopnjo zlepka, dokler ostane vsaj "malo prostora" za n_knots>=2
    while (n_unique_ages - eff_degree - 1) < 2 and eff_degree > 1:
        eff_degree -= 1

    rank_max_knots = max(2, n_unique_ages - eff_degree - 1)
    eff_knots = max(2, min(n_knots, knots_cap, rank_max_knots))

    if (eff_knots, eff_degree) != (n_knots, degree):
        print(f"    [opozorilo] Samo {n_unique_ages} razlicnih starosti v teh "
              f"podatkih - zmanjsujem kompleksnost zlepka iz "
              f"(n_knots={n_knots}, degree={degree}) na "
              f"(n_knots={eff_knots}, degree={eff_degree}), da model ni "
              f"prekomerno prilagojen sumu (in/ali sploh mozno izracunati). "
              f"Z vec podatki/bolj raznolikimi starostmi bo krivulja lahko "
              f"bolj prilagodljiva (gladka, a manj toga).")

    return eff_knots, eff_degree


def fit_gamlss_normative(age: np.ndarray, value: np.ndarray, n_knots: int = 6, degree: int = 3,
                          sigma_varies_with_age: bool = False):
    """Zgradi GAMLSS model: value ~ f(age) za mu (in po zelji tudi sigma) (LogNormal).

    Fit temelji IZKLJUCNO na podanih (age, value) parih - torej samo na
    vasih zdravih osebah. LITERATURE_NORMS se tu ne uporablja nikjer.

    LogNormal je primerna izbira za cas izvedbe (pozitiven, desno
    zamaknjen). `mu` (mediana) je VEDNO modelirana kot gladka funkcija
    starosti (B-zlepki), kar zajame znano nelinearno (U-obliko)
    odvisnost od starosti (glejte Sliki 2-3 v Wang et al., 2015).

    `sigma` (varianca) je PRIVZETO konstantna (ne odvisna od starosti).
    Razlog: ce imate malo meritev na starost (npr. 2 na starost, kot
    pri majhnem pilotnem vzorcu), en sam "odstopajoc" trial na doloceni
    starosti lahko povzroci, da model oceni ZELO visoko lokalno varianco
    tocno na tisti starosti - to se v grafu vidi kot ostre, nefiziolo-
    ske "konice" v zgornjih centilih (90., 97.) tocno na starostih, kjer
    imate podatke, namesto gladke krivulje. Ce imate dovolj podatkov
    (veliko razlicnih starosti, vec trialov na starost), lahko
    `sigma_varies_with_age=True`, da varianca sledi starosti (npr. vecja
    pri otrocih/starejsih) - a preverite graf, ce se konice pojavijo.

    Kompleksnost zlepka za mu se AVTOMATSKO zmanjsa, ce je premalo
    razlicnih starosti v podatkih (glej `_adaptive_spline_complexity`).

    Returns
    -------
    model : fitted OnlineDistributionalRegression
    spline : fitted SplineTransformer (potreben za predict na novih starostih)
    """
    age = np.asarray(age, dtype=float).reshape(-1, 1)
    value = np.asarray(value, dtype=float)

    n_unique = len(np.unique(age))
    eff_knots, eff_degree = _adaptive_spline_complexity(n_unique, n_knots, degree)

    spline = SplineTransformer(degree=eff_degree, n_knots=eff_knots,
                                include_bias=False, extrapolation="linear")
    X = spline.fit_transform(age)

    sigma_eq = "all" if sigma_varies_with_age else "intercept"
    equation = {0: "all", 1: sigma_eq}
    model = OnlineDistributionalRegression(
        distribution=LogNormal(),
        equation=equation,
        fit_intercept=True,
        method="ols",
        ic="bic",
    )
    model.fit(X=X, y=value)
    return model, spline


def predict_percentile_curves(model, spline, age_grid: np.ndarray,
                               percentiles=(0.03, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97)) -> pd.DataFrame:
    """Izracuna normativne centilne krivulje na mreži starosti."""
    Xg = spline.transform(age_grid.reshape(-1, 1))
    theta = model.predict_distribution_parameters(X=Xg)
    dist = LogNormal()
    out = {"age": age_grid}
    for p in percentiles:
        out[f"p{int(p * 100):02d}"] = dist.ppf(np.full(len(age_grid), p), theta)
    return pd.DataFrame(out)


def compute_percentiles_for_subjects(model, spline, age: np.ndarray, value: np.ndarray) -> np.ndarray:
    """Za vsako (age, value) meritev vrne percentil (0-1) glede na normativni model.

    Visok percentil (npr. > 0.90-0.95) za skupni cas izvedbe kaze na
    znacilno pocasnejso izvedbo od pricakovane za dano starost.
    """
    age = np.asarray(age, dtype=float).reshape(-1, 1)
    Xg = spline.transform(age)
    theta = model.predict_distribution_parameters(X=Xg)
    dist = LogNormal()
    return dist.cdf(np.asarray(value, dtype=float), theta)


# ---------------------------------------------------------------
# 4) Vizualizacija + primerjava z literaturo (SAMO na koncu, samo za oko)
# ---------------------------------------------------------------
def plot_normative_curves(curves: pd.DataFrame, raw_age: np.ndarray, raw_value: np.ndarray,
                           hand: str, lit_col_prefix: str, out_path: str,
                           show_literature: bool = True):
    """Nariše GAMLSS model; literaturne norme se dodajo SAMO ce show_literature=True
    in SAMO kot dodatna referencna krivulja - fit modela je ze zakljucen prej."""
    fig, ax = plt.subplots(figsize=(8, 5.5))

    ax.scatter(raw_age, raw_value, s=12, alpha=0.25, color="gray", label="posamezne meritve (zdravi)")

    centile_labels = {"p03": "3.", "p10": "10.", "p25": "25.", "p50": "50. (median)",
                       "p75": "75.", "p90": "90.", "p97": "97."}
    for col, label in centile_labels.items():
        lw = 2.2 if col == "p50" else 1.2
        ax.plot(curves["age"], curves[col], lw=lw, label=f"{label} centil")

    if show_literature:
        for sex_key, marker in [("male", "^"), ("female", "v")]:
            col = f"{sex_key}_{lit_col_prefix}"
            if col in LITERATURE_NORMS.columns:
                ax.plot(LITERATURE_NORMS["age_mid"], LITERATURE_NORMS[col],
                         marker=marker, ls="--", ms=5, color="black", alpha=0.7,
                         label=f"Wang et al. 2015 - povprečje ({sex_key})")

    ax.set_xlabel("Starost (leta)")
    ax.set_ylabel("Skupni čas izvedbe (s)")
    ax.set_title(f"Normativna krivulja 9-HPT - {hand} roka")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------
# 5) Glavni potek
# ---------------------------------------------------------------
def main(metadata_csv: str, exam_test_data_csv: str,
         value_col: str = VALUE_COL, show_literature: bool = True):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_and_merge(metadata_csv, exam_test_data_csv)

    # samo zdrave osebe za fit (tu so itak vse, ker je vir healthy_patients.csv)
    df = df[df["group"].str.lower() == "healthy"].copy()
    df = flag_implausible_durations(df, value_col)

    df.to_csv(OUTPUT_DIR / "9hpt_merged.csv", index=False)

    averaged_df = average_trials_per_patient_hand(df, value_col)
    averaged_df.to_csv(
        OUTPUT_DIR / "9hpt_patient_hand_averages.csv", index=False
    )
    print(
        f"Povpreceni poskusi: {len(averaged_df)} kombinacij oseba-roka "
        f"iz {int(averaged_df['n_attempts'].sum())} veljavnih izvedb."
    )

    for hand, lit_prefix in [("dominant", "dominant"), ("non_dominant", "non_dominant")]:
        sub = averaged_df[averaged_df["hand"] == hand].dropna(
            subset=["age", value_col]
        )
        n_unique_ages = sub["age"].nunique()
        print(f"[{hand}] N={len(sub)} meritev, {n_unique_ages} razlicnih starosti.")

        if sub.empty:
            print(f"[{hand}] ni podatkov - preskakujem.")
            continue
        if n_unique_ages < 3:
            print(f"[{hand}] premalo razlicnih starosti ({n_unique_ages}) za "
                  f"GAMLSS model (potrebne vsaj 3) - preskakujem. Ko bo vec "
                  f"zdravih oseb razlicnih starosti, poženite znova.")
            continue

        model, spline = fit_gamlss_normative(sub["age"].values, sub[value_col].values)

        age_grid = np.linspace(sub["age"].min(), sub["age"].max(), 200)
        curves = predict_percentile_curves(model, spline, age_grid)
        curves.to_csv(OUTPUT_DIR / f"9hpt_centile_curves_{hand}.csv", index=False)

        plot_normative_curves(
            curves, sub["age"].values, sub[value_col].values,
            hand=hand, lit_col_prefix=lit_prefix,
            out_path=str(OUTPUT_DIR / f"9hpt_normative_{hand}.png"),
            show_literature=show_literature,
        )

        sub = sub.copy()
        sub["percentile"] = compute_percentiles_for_subjects(
            model, spline, sub["age"].values, sub[value_col].values
        )
        sub.to_csv(OUTPUT_DIR / f"9hpt_subject_percentiles_{hand}.csv", index=False)

        print(f"[{hand}] model in krivulje shranjeni.")


if __name__ == "__main__":
    main(
        metadata_csv=str(OUTPUT_DIR / "healthy_patients.csv"),
        exam_test_data_csv=str(OUTPUT_DIR / "ExamTestData-2026-07-10.csv"),
    )
