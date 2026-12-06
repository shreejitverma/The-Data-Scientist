"""Numbers quoted in 06-Ethics-Privacy-and-Responsible-Data-Science.md.

A synthetic population shows why removing names is not anonymization.

Run from this folder: python ethics_privacy_and_responsible_data_science.py
"""

from __future__ import annotations

import hashlib
import time

import numpy as np
import pandas as pd

N_PEOPLE = 100_000
N_ZIPS = 20


def population(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dob = pd.Timestamp("1940-01-01") + pd.to_timedelta(rng.integers(0, 80 * 365, N_PEOPLE), "D")
    return pd.DataFrame(
        {
            "person_id": np.arange(N_PEOPLE),
            "zip": rng.integers(0, N_ZIPS, N_PEOPLE) + 94100,
            "dob": dob,
            "sex": rng.choice(["F", "M"], N_PEOPLE),
        }
    )


def class_sizes(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Size of the equivalence class (rows sharing the quasi-identifier values) for every row."""
    return df.groupby(cols)[cols[0]].transform("size")


def example_1_uniqueness() -> None:
    pop = population()
    pop["birth_year"] = pop["dob"].dt.year
    pop["age_band"] = (2026 - pop["birth_year"]) // 10 * 10
    pop["zip3"] = pop["zip"] // 10  # coarser area: 2 areas instead of 20 ZIPs
    rows = {
        "zip, full birth date, sex": ["zip", "dob", "sex"],
        "zip, birth year, sex": ["zip", "birth_year", "sex"],
        "zip3, 10-year age band, sex": ["zip3", "age_band", "sex"],
    }
    out = {}
    for label, cols in rows.items():
        k = class_sizes(pop, cols)
        out[label] = (float((k == 1).mean()), int(k.min()), float((k < 5).mean()))
        print(f"ex1 {label:28s} unique={out[label][0]:.4f} min k={out[label][1]}", end=" ")
        print(f"share in classes under 5={out[label][2]:.4f}")
    lam = N_PEOPLE / N_ZIPS / (80 * 365 * 2)
    print(f"ex1 expected people per (zip, dob, sex) cell={lam:.4f}", end=" ")
    print(f"P(unique)~exp(-lam)={np.exp(-lam):.4f}")
    assert round(out["zip, full birth date, sex"][0], 4) == 0.9174
    assert round(lam, 4) == 0.0856 and round(np.exp(-lam), 3) == 0.918
    assert out["zip, birth year, sex"][:2] == (0.0, 15)
    assert out["zip3, 10-year age band, sex"][1] == 905


def example_2_linkage_attack() -> None:
    """Join a de-named health extract to a public voter roll on zip, birth date and sex."""
    rng = np.random.default_rng(1)
    pop = population()
    patients = pop.sample(5_000, random_state=1).assign(
        diagnosis=lambda d: rng.choice(["asthma", "diabetes", "depression", "none"], len(d))
    )
    released = patients.drop(columns="person_id")  # "anonymized": no names, no IDs
    voters = pop.sample(frac=0.6, random_state=2).rename(columns={"person_id": "voter_name"})
    qi = ["zip", "dob", "sex"]
    voters["matches"] = voters.groupby(qi)["voter_name"].transform("size")
    linked = released.reset_index().merge(voters[voters["matches"] == 1], on=qi, how="inner")
    correct = (linked["voter_name"].to_numpy() == patients.loc[linked["index"], "person_id"]).mean()
    share = len(linked) / len(released)
    print(f"ex2 released={len(released)} uniquely linked={len(linked)} ({share:.3f})")
    print(f"ex2 linked identities correct={correct:.3f}")
    reidentified = share * correct
    print(f"ex2 patients correctly re-identified with their diagnosis={reidentified:.3f}")
    assert len(linked) == 2950 and round(share, 3) == 0.59
    assert round(correct, 3) == 0.973 and round(reidentified, 3) == 0.574


def example_3_hashing_is_not_anonymization() -> None:
    """An unsalted hash of a six-digit ID is reversed by hashing every possible ID."""
    secret_id = "482913"
    leaked = hashlib.sha256(secret_id.encode()).hexdigest()
    t0 = time.perf_counter()
    table = {hashlib.sha256(f"{i:06d}".encode()).hexdigest(): f"{i:06d}" for i in range(1_000_000)}
    seconds = time.perf_counter() - t0
    print(f"ex3 hashed all 1,000,000 IDs in {seconds:.1f} s", end=" ")
    print(f"reversed {leaked[:12]}... to {table[leaked]}")
    assert table[leaked] == secret_id
    assert seconds < 30


if __name__ == "__main__":
    example_1_uniqueness()
    example_2_linkage_attack()
    example_3_hashing_is_not_anonymization()
