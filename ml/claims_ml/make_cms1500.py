"""Generate synthetic CMS-1500 forms with known ground truth.

Each form is written as a clean PDF (text read straight from the file) and as a noisy scan
(rotated, blurred, speckled, JPEG-compressed, then read with Tesseract OCR). Extractors get the text.

Sources: `synthea` reads the CSVs from scripts/download_synthea.sh; `builtin` needs no download and
draws from small invented lists. The layout is a simplified drawing with CMS-1500 box numbers, not
the official form. Codes are SNOMED CT (docs/decisions.md, 004).

Needs pdftotext/pdftoppm (poppler-utils) and tesseract on the PATH.
Usage: python -m claims_ml.make_cms1500 [--source builtin] [--split test] [--n 60]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from claims_ml.extraction_schema import ClaimForm, Diagnosis, ServiceLine

REPO = Path(__file__).resolve().parents[2]
SYNTHEA = REPO / "data" / "raw" / "synthea" / "csv"
OUT = REPO / "data" / "cms1500"
# Rules and prompts are written looking at `dev` only; `test` is for the reported numbers.
SPLIT_SEEDS = {"dev": 7, "test": 42}

FIRST = {"M": ["James", "Carlos", "Wei", "Omar", "Daniel", "Peter", "Luis", "Andre"],
         "F": ["Maria", "Olivia", "Aisha", "Joan", "Elena", "Grace", "Priya", "Susan"]}
LAST = ["Miller", "O'Connor", "Garcia", "Nguyen", "Smith-Jones", "Kowalski", "Silva", "Brown", "Haddad", "Lindqvist"]
STREETS = ["Maple St", "Oak Avenue", "2nd St Apt 4", "Harbor Rd", "Mill Lane", "Park Blvd Unit 12"]
CITIES = [("Boston", "MA", "02118"), ("Worcester", "MA", "01608"), ("Hartford", "CT", "06103"),
          ("Providence", "RI", "02903"), ("Nashua", "NH", "03060"), ("New Bedford", "MA", "02740")]
CONDITIONS = [("44054006", "Diabetes mellitus type 2"), ("59621000", "Essential hypertension"),
              ("195662009", "Acute viral pharyngitis"), ("444814009", "Viral sinusitis"),
              ("10509002", "Acute bronchitis"), ("55822004", "Hyperlipidemia"),
              ("271737000", "Anemia"), ("65363002", "Otitis media"), ("40055000", "Chronic sinusitis")]
PROCEDURES = [("430193006", 35, 250), ("710824005", 60, 450), ("171207006", 40, 300), ("399208008", 90, 700),
              ("117015009", 25, 180), ("76601001", 20, 120), ("23426006", 80, 600), ("73761001", 900, 4200)]


@dataclass
class Encounter:
    """The facts a claim is built from, whatever the source."""
    first: str
    last: str
    sex: str
    birth: date
    address: str
    city: str
    state: str
    zip: str
    provider: str
    diagnoses: list[tuple[str, str]]
    procedures: list[tuple[str, date, float]]


def builtin_encounters(n: int, rng: random.Random) -> list[Encounter]:
    out = []
    for _ in range(n):
        sex = rng.choice("MF")
        city, state, zip_code = rng.choice(CITIES)
        day = date(2024, 1, 1) + timedelta(days=rng.randrange(700))
        out.append(Encounter(
            rng.choice(FIRST[sex]), rng.choice(LAST), sex,
            date(1935, 1, 1) + timedelta(days=rng.randrange(80 * 365)),
            f"{rng.randint(1, 1999)} {rng.choice(STREETS)}", city, state, zip_code,
            f"{rng.choice(LAST)}, {rng.choice(FIRST[rng.choice('MF')])}",
            rng.sample(CONDITIONS, rng.randint(1, 4)),
            [(code, day + timedelta(days=rng.randrange(3)), rng.uniform(lo, hi))
             for code, lo, hi in rng.sample(PROCEDURES, rng.randint(1, 6))]))
    return out


def synthea_encounters(n: int, rng: random.Random, root: Path = SYNTHEA) -> list[Encounter]:
    def rows(name: str) -> list[dict]:
        with (root / f"{name}.csv").open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def name(raw: str) -> str:
        return re.sub(r"\d+", "", raw).strip()  # Synthea appends digits: "Abby752"

    patients = {r["Id"]: r for r in rows("patients")}
    providers = {r["Id"]: r for r in rows("providers")}
    conditions, procedures = defaultdict(dict), defaultdict(list)
    for r in rows("conditions"):
        conditions[r["ENCOUNTER"]][r["CODE"]] = r["DESCRIPTION"]
    for r in rows("procedures"):
        procedures[r["ENCOUNTER"]].append((r["CODE"], date.fromisoformat(r["START"][:10]), float(r["BASE_COST"])))
    # One encounter per patient, and only those with something to bill for a stated reason.
    usable = {}
    for e in sorted(rows("encounters"), key=lambda r: r["Id"]):
        if e["Id"] in conditions and e["Id"] in procedures:
            usable.setdefault(e["PATIENT"], e)
    if len(usable) < n:
        raise ValueError(f"only {len(usable)} usable Synthea patients, {n} requested")
    out = []
    for e in rng.sample(list(usable.values()), n):
        p = patients[e["PATIENT"]]
        doctor = name(providers[e["PROVIDER"]]["NAME"]).split()
        out.append(Encounter(
            name(p["FIRST"]), name(p["LAST"]), p["GENDER"], date.fromisoformat(p["BIRTHDATE"]),
            p["ADDRESS"], p["CITY"], {"Massachusetts": "MA"}.get(p["STATE"], p["STATE"]), p["ZIP"].zfill(5),
            f"{doctor[-1]}, {doctor[0]}", list(conditions[e["Id"]].items())[:4], procedures[e["Id"]][:6]))
    return out


def to_claim(e: Encounter, rng: random.Random) -> ClaimForm:
    """Add the billing details an encounter does not have. All identifiers are random."""
    sep = rng.choice([" ", "/", "-"])  # billing systems print dates differently
    lines = [ServiceLine(service_date=day.strftime(f"%m{sep}%d{sep}%y"), procedure_code=code,
                         diagnosis_pointer="".join(sorted(rng.sample("ABCD"[:len(e.diagnoses)],
                                                                    rng.randint(1, len(e.diagnoses))))),
                         charge=f"{cost:.2f}", units=str(rng.choice([1, 1, 1, 2, 3])))
             for code, day, cost in e.procedures]
    total = sum(float(x.charge) for x in lines)
    name = f"{e.last}, {e.first}"
    dependent = rng.random() < 0.3  # the insured is then a relative, so boxes 2 and 4 differ
    insured = f"{e.last}, {rng.choice(FIRST[rng.choice('MF')])}" if dependent else name
    return ClaimForm(
        insured_id=f"{rng.choice('WXYZ')}{rng.randrange(10**8, 10**9)}",
        patient_name=name, patient_birth_date=e.birth.strftime(f"%m{sep}%d{sep}%Y"), patient_sex=e.sex,
        insured_name=insured, patient_address=e.address, patient_city=e.city, patient_state=e.state,
        patient_zip=e.zip, diagnoses=[Diagnosis(code=c, description=d) for c, d in e.diagnoses],
        service_lines=lines, patient_account=f"ACC-{rng.randrange(10**5, 10**6)}",
        total_charge=f"{total:.2f}", amount_paid=f"{total * rng.choice([0, 0.2, 0.5]):.2f}",
        provider_name=e.provider,
        provider_npi=str(rng.randrange(9 * 10**9, 10**10)))  # real NPIs start with 1 or 2


def render_pdf(form: ClaimForm, path: Path) -> None:
    c = canvas.Canvas(str(path), pagesize=letter, invariant=1)
    width = letter[0]

    def row(y: float, cells: list[tuple[float, str, str]]) -> None:
        """Boxes side by side: small label on top, typed value below."""
        c.line(36, y + 12, width - 36, y + 12)
        for x, label, value in cells:
            c.setFont("Helvetica", 7)
            c.drawString(x, y + 3, label)
            c.setFont("Courier", 10)
            c.drawString(x, y - 10, value)

    c.setFont("Helvetica-Bold", 11)
    c.drawString(40, 750, "HEALTH INSURANCE CLAIM FORM")
    c.setFont("Helvetica", 7)
    c.drawString(330, 750, "SYNTHETIC SAMPLE - NOT A REAL PATIENT")
    sex = "[X] M  [ ] F" if form.patient_sex == "M" else "[ ] M  [X] F"
    relation = "[X] SELF" if form.insured_name == form.patient_name else "[X] OTHER"
    row(715, [(40, "1. TYPE", "[X] GROUP HEALTH PLAN"), (380, "1a. INSURED'S I.D. NUMBER", form.insured_id)])
    row(680, [(40, "2. PATIENT'S NAME (Last, First)", form.patient_name),
              (220, "3. PATIENT'S BIRTH DATE / SEX", f"{form.patient_birth_date}   {sex}"),
              (410, "4. INSURED'S NAME (Last, First)", form.insured_name)])
    row(645, [(40, "5. PATIENT'S ADDRESS (No., Street)", form.patient_address),
              (380, "6. RELATIONSHIP TO INSURED", relation)])
    row(610, [(40, "CITY", form.patient_city), (220, "STATE", form.patient_state), (380, "ZIP CODE", form.patient_zip)])
    c.line(36, 587, width - 36, 587)
    c.setFont("Helvetica", 7)
    c.drawString(40, 577, "21. DIAGNOSIS OR NATURE OF ILLNESS OR INJURY")
    c.setFont("Courier", 10)
    for i, d in enumerate(form.diagnoses):
        c.drawString(40, 562 - 14 * i, f"{'ABCD'[i]}.  {d.code}")
        c.drawString(200, 562 - 14 * i, d.description[:60])
    cols = [(40, "24. A. DATE OF SERVICE"), (170, "D. PROCEDURE"), (320, "E. POINTER"),
            (410, "F. CHARGES"), (510, "G. UNITS")]
    c.line(36, 502, width - 36, 502)
    c.setFont("Helvetica", 7)
    for x, label in cols:
        c.drawString(x, 492, label)
    c.setFont("Courier", 10)
    for i, s in enumerate(form.service_lines):
        for (x, _), v in zip(cols, (s.service_date, s.procedure_code, s.diagnosis_pointer, s.charge, s.units)):
            c.drawString(x, 476 - 16 * i, v)
    row(360, [(40, "26. PATIENT'S ACCOUNT NO.", form.patient_account), (300, "28. TOTAL CHARGE", f"$ {form.total_charge}"),
              (450, "29. AMOUNT PAID", f"$ {form.amount_paid}")])
    row(325, [(40, "33. BILLING PROVIDER (Last, First)", form.provider_name), (380, "33a. NPI", form.provider_npi)])
    c.line(36, 305, width - 36, 305)
    c.save()


def degrade(img: Image.Image, seed: int) -> Image.Image:
    """Imitate a poor fax or photocopy: slight tilt, soft focus, speckle, faded ink, heavy JPEG."""
    rng = np.random.default_rng(seed)
    img = img.convert("L").rotate(rng.uniform(-0.8, 0.8), resample=Image.Resampling.BICUBIC, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.7, 1.2)))
    a = np.asarray(img, dtype=np.float32)
    a = 255 - (255 - a) * rng.uniform(0.6, 0.9)
    a += rng.normal(0, rng.uniform(10, 25), a.shape)
    buf = io.BytesIO()
    Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=int(rng.integers(35, 60)))
    return Image.open(buf)


def _run(*cmd: str) -> str:
    # One thread per OCR process: we already run several forms side by side.
    return subprocess.run(cmd, check=True, capture_output=True, text=True,
                          env=os.environ | {"OMP_THREAD_LIMIT": "1"}).stdout


def write_form(form: ClaimForm, stem: Path, seed: int) -> None:
    pdf, png = stem.with_suffix(".pdf"), stem.with_suffix(".noisy.png")
    render_pdf(form, pdf)
    stem.with_suffix(".gold.json").write_text(form.model_dump_json(indent=1))
    stem.with_suffix(".clean.txt").write_text(_run("pdftotext", "-layout", str(pdf), "-"))
    raw = subprocess.run(["pdftoppm", "-r", "150", "-gray", "-singlefile", str(pdf)], check=True,
                         capture_output=True).stdout
    degrade(Image.open(io.BytesIO(raw)), seed).save(png)
    stem.with_suffix(".noisy.txt").write_text(
        _run("tesseract", str(png), "-", "--psm", "6", "-c", "preserve_interword_spaces=1"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["builtin", "synthea"], default="builtin")
    ap.add_argument("--split", choices=list(SPLIT_SEEDS), default="test")
    ap.add_argument("--n", type=int, default=60)
    args = ap.parse_args()
    seed = SPLIT_SEEDS[args.split]
    rng = random.Random(seed)
    encounters = (builtin_encounters if args.source == "builtin" else synthea_encounters)(args.n, rng)
    out = OUT / args.source / args.split
    shutil.rmtree(out, ignore_errors=True)  # never mix forms from two runs
    out.mkdir(parents=True)
    jobs = [(to_claim(e, rng), out / f"form_{i:03d}", seed * 10_000 + i) for i, e in enumerate(encounters)]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(lambda j: write_form(*j), jobs))
    (out / "manifest.json").write_text(json.dumps(
        {"source": args.source, "split": args.split, "seed": seed, "n": args.n,
         "ocr": _run("tesseract", "--version").splitlines()[0]}, indent=2))
    print(f"wrote {args.n} forms to {out}")


if __name__ == "__main__":
    main()
