"""Turning a probability into an action.

NIRVISH does not diagnose and does not pick a drug. India treats all four medically
important species with the same polyvalent antivenom, so species does not change the
vial - it changes what the receiving facility must be ready for, and therefore where
the victim should go.

  neurotoxic (cobras, kraits)         paralysis, respiratory failure -> ventilator
  haemotoxic (Russell's, saw-scaled)  bleeding, kidney injury -> blood bank

Under uncertainty we always fail safe and treat the bite as venomous.
"""
import json
import math
from dataclasses import dataclass, asdict, field
from pathlib import Path

from .config import SPECIES_SYNDROME, SYNDROME_CAPABILITY
from .selective import ABSTAIN, VENOMOUS

FIRST_AID_DO = [
    "Move away from the snake. Do not try to catch or kill it.",
    "Keep the person still and calm - movement spreads venom faster.",
    "Splint the bitten limb and keep it at or below heart level.",
    "Remove rings, bangles and watches before swelling starts.",
    "Get to a facility with antivenom now, lying on the side.",
]

FIRST_AID_DONT = [
    "No tourniquet. It causes limb loss and does not stop venom.",
    "Do not cut, suck or apply electric shock to the bite.",
    "Do not scrub the bite - residue helps identify the snake.",
    "No alcohol, sedatives or aspirin.",
    "Do not wait for symptoms before travelling.",
]

HEALER_WARNING = ("Going to a traditional healer first is the most common reason people "
                  "reach hospital too late. Travel straight to a facility with antivenom.")

DISCLAIMER = ("NIRVISH is a decision-support prototype, not a medical device and not a "
              "diagnosis. It never selects or withholds treatment. Any suspected snakebite "
              "needs immediate professional care regardless of what this system says.")


@dataclass
class Facility:
    id: str
    name: str
    kind: str
    lat: float
    lon: float
    has_antivenom: bool
    antivenom_vials: int
    has_ventilator: bool
    has_blood_bank: bool
    has_dialysis: bool
    stock_reported_hours_ago: float
    is_simulated: bool = True

    def caps(self):
        c = set()
        if self.has_antivenom: c.add("antivenom")
        if self.has_ventilator: c.add("ventilator")
        if self.has_blood_bank: c.add("blood_bank")
        if self.has_dialysis: c.add("dialysis")
        return c

    def as_dict(self):
        return asdict(self)


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * r * math.asin(math.sqrt(a))


# Real Rajasthan towns; every operational attribute below is simulated.
_ROWS = [
    ("Jaipur - SMS Medical College", "Medical College", 26.9060, 75.8140, 1, 84, 1, 1, 1, 1.5),
    ("Jaipur - Jhotwara CHC", "CHC", 26.9430, 75.7460, 1, 12, 0, 0, 0, 6.0),
    ("Chomu CHC", "CHC", 27.1670, 75.7220, 0, 0, 0, 0, 0, 11.0),
    ("Sikar District Hospital", "District Hospital", 27.6094, 75.1399, 1, 31, 1, 1, 0, 3.0),
    ("Dausa District Hospital", "District Hospital", 26.8890, 76.3340, 1, 18, 0, 1, 0, 4.5),
    ("Bagru PHC", "PHC", 26.8130, 75.5460, 0, 0, 0, 0, 0, 20.0),
    ("Phulera PHC", "PHC", 26.8730, 75.2410, 1, 4, 0, 0, 0, 9.0),
    ("Tonk District Hospital", "District Hospital", 26.1650, 75.7900, 1, 22, 1, 1, 1, 2.0),
    ("Alwar District Hospital", "District Hospital", 27.5530, 76.6250, 1, 27, 1, 1, 0, 5.0),
    ("Ajmer - JLN Medical College", "Medical College", 26.4499, 74.6399, 1, 61, 1, 1, 1, 1.0),
    ("Kotputli CHC", "CHC", 27.7020, 76.1990, 0, 0, 0, 0, 0, 14.0),
    ("Bandikui CHC", "CHC", 27.0470, 76.5730, 1, 7, 0, 0, 0, 8.0),
]


def load_facilities(path=None):
    path = path or Path(__file__).resolve().parents[2] / "data" / "facilities.json"
    if path.exists():
        return [Facility(**f) for f in json.loads(path.read_text())["facilities"]]
    return [Facility(f"FAC-{i:03d}", n, k, la, lo, bool(av), v, bool(ve), bool(bb), bool(dz), hr)
            for i, (n, k, la, lo, av, v, ve, bb, dz, hr) in enumerate(_ROWS)]


def route(lat, lon, syndrome, facilities, speed_kmh=32, top_n=4):
    """Rank by time to treatment. A facility that cannot treat is a delay, not a destination."""
    need = set(SYNDROME_CAPABILITY.get(syndrome, ())) or {"antivenom"}
    out = []
    for f in facilities:
        d = haversine(lat, lon, f.lat, f.lon)
        missing = sorted(need - f.caps())
        hrs = f.stock_reported_hours_ago
        row = f.as_dict()
        row.update({
            "distance_km": round(d, 1),
            "eta_minutes": round(60 * d / speed_kmh),
            "meets_requirements": not missing,
            "missing_capabilities": missing,
            "stock_confidence": "fresh" if hrs <= 6 else "ageing" if hrs <= 12 else "stale",
        })
        out.append(row)
    out.sort(key=lambda r: (not r["meets_requirements"], r["eta_minutes"]))
    return out[:top_n]


@dataclass
class Triage:
    decision: str
    p_venomous: float
    confidence_band: str
    syndrome: str
    syndrome_basis: str
    action: str
    first_aid_do: list = field(default_factory=lambda: list(FIRST_AID_DO))
    first_aid_do_not: list = field(default_factory=lambda: list(FIRST_AID_DONT))
    warning: str = HEALER_WARNING
    facilities: list = field(default_factory=list)
    disclaimer: str = DISCLAIMER

    def as_dict(self):
        return asdict(self)


def triage(p, decision_code, lat=None, lon=None, facilities=None, species=None):
    if decision_code == VENOMOUS:
        decision = "venomous"
        action = "Treat as a venomous bite. Reach a facility with antivenom now, without waiting for symptoms."
    elif decision_code == ABSTAIN:
        decision = "uncertain"
        action = ("The model is not confident. Treat this as a venomous bite - that is the safe "
                  "default - and reach a facility with antivenom now.")
    else:
        decision = "non_venomous"
        action = ("Envenoming looks unlikely, but a photograph cannot rule it out. Go to a health "
                  "facility for observation, and return at once if eyelids droop, breathing or "
                  "swallowing becomes hard, or bleeding or swelling worsens.")

    if species and decision == "venomous" and species in SPECIES_SYNDROME:
        syndrome = SPECIES_SYNDROME[species]
        basis = f"species prediction ({species})"
    elif decision in ("venomous", "uncertain"):
        syndrome = "uncertain"
        basis = "no reliable species call - facility should be ready for both presentations"
    else:
        syndrome = "none"
        basis = "no envenoming syndrome anticipated"

    band = ("high" if p >= .85 or p <= .15 else "moderate" if p >= .7 or p <= .3 else "low")

    facs = []
    if lat is not None and lon is not None:
        facs = route(lat, lon, syndrome if syndrome != "none" else "neurotoxic",
                     facilities if facilities is not None else load_facilities())

    return Triage(decision, float(p), band, syndrome, basis, action, facilities=facs)
