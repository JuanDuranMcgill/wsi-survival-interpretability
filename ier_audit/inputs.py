"""What the user gives the audit, and the checks run on it before anything is computed.

Every table is keyed by a patient id. Ids that do not match are never dropped silently: no table may name a patient
who has no outcome. Patients with an outcome but no risk score, and feature or clinical tables that miss some patients
(a slide that failed, say), are reported as warnings; check E's first question (features against the outcome, no
model involved) uses every patient with an outcome, as the paper did.

Coalition table: for each of the 2**R combinations of kept tissue types, one risk per patient. Row `mask` holds the
risks with the tissue types whose bit is set kept and the others hidden (bit r set = tissue type r kept), so row 0 has
every tissue type hidden and the last row has all of them kept.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

BIT_ORDER = "bit r set = tissue type r kept"


class InputError(ValueError):
    """The inputs cannot be audited as given; the message says what to fix."""


def _ids(x):
    return np.asarray(x).astype(str)


def _read_table(path):
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix in (".parquet", ".pq") else pd.read_csv(path, dtype={"patient_id": str})
    if "patient_id" not in df.columns:
        raise InputError(f"{path.name}: no patient_id column")
    df["patient_id"] = df["patient_id"].astype(str)
    return df


@dataclass
class Outcomes:
    patient_id: np.ndarray
    time: np.ndarray
    event: np.ndarray
    group: np.ndarray | None = None

    def __post_init__(self):
        self.patient_id = _ids(self.patient_id)
        self.time = np.asarray(self.time, dtype=float)
        self.event = np.asarray(self.event)
        if self.group is not None:
            missing = int(pd.isna(pd.Series(self.group, dtype=object)).sum())
            if missing:
                raise InputError(f"outcomes: {missing} patients have no group; give every patient a group, or leave "
                                 f"the group column out to compare all patients together")
            self.group = np.asarray(self.group).astype(str)

    @classmethod
    def from_frame(cls, df):
        missing = {"patient_id", "time", "event"} - set(df.columns)
        if missing:
            raise InputError(f"outcomes: missing column(s) {sorted(missing)}")
        return cls(df["patient_id"], df["time"], df["event"], df["group"] if "group" in df.columns else None)

    def frame(self):
        d = pd.DataFrame({"time": self.time, "event": self.event.astype(int)}, index=pd.Index(self.patient_id,
                                                                                               name="patient_id"))
        d["group"] = self.group if self.group is not None else "all"
        return d


@dataclass
class Risk:
    patient_id: np.ndarray
    risk: np.ndarray

    def __post_init__(self):
        self.patient_id = _ids(self.patient_id)
        self.risk = np.asarray(self.risk, dtype=float)

    @classmethod
    def from_frame(cls, df, groups=None):
        """With a round column (one held-out risk per patient and round), each round's risks are z-scored within
        group (0 for a group with one patient or no spread in that round) and then averaged per patient, as the paper
        did (analysis/pancan/check_r_core.oob_risk): each round is a different model with its own offset and scale.
        groups: patient id -> group; None compares all patients together."""
        if not {"patient_id", "risk"} <= set(df.columns):
            raise InputError("risk: needs columns patient_id and risk (and optionally round)")
        df = df.assign(patient_id=df["patient_id"].astype(str), risk=pd.to_numeric(df["risk"], errors="coerce"))
        if "round" in df.columns:
            g = df["patient_id"].map(groups) if groups is not None else pd.Series("all", index=df.index)
            df = df.assign(_g=g.fillna("unknown").astype(str))

            def z(x):
                sd = x.std(ddof=0)
                return (x - x.mean()) / sd if sd > 0 else x * 0.0
            df["risk"] = df.groupby(["round", "_g"])["risk"].transform(z)
            df = df.groupby("patient_id", sort=False, as_index=False)["risk"].mean()
        return cls(df["patient_id"], df["risk"])

    def series(self):
        return pd.Series(self.risk, index=pd.Index(self.patient_id, name="patient_id"), name="risk")


@dataclass
class CoalitionRound:
    tissue_types: list
    patient_ids: np.ndarray
    coalition_risks: np.ndarray
    weights: np.ndarray | None = None

    def __post_init__(self):
        self.tissue_types = [str(t) for t in self.tissue_types]
        self.patient_ids = _ids(self.patient_ids)
        self.coalition_risks = np.asarray(self.coalition_risks, dtype=float)
        if self.weights is not None:
            self.weights = np.asarray(self.weights, dtype=float)


@dataclass
class FeatureFamily:
    name: str
    table: pd.DataFrame
    primary: bool = False
    use_in_r: bool = False
    explain_with: str | None = None     # check E's second question: join this family with another (e.g. "tissue")
    control: str | None = None          # check E's positive control: a feature expected to be protective (HR < 1)

    def __post_init__(self):
        if "patient_id" in self.table.columns:
            self.table = self.table.assign(patient_id=self.table["patient_id"].astype(str))

    def features(self):
        return [c for c in self.table.columns if c != "patient_id"]


@dataclass
class AuditInputs:
    outcomes: Outcomes
    risk: Risk
    rounds: list = field(default_factory=list)
    families: list = field(default_factory=list)
    clinical: pd.DataFrame | None = None

    def __post_init__(self):
        if self.clinical is not None and "patient_id" in self.clinical.columns:
            self.clinical = self.clinical.assign(patient_id=self.clinical["patient_id"].astype(str))

    def validate(self):
        """Raise InputError for anything that cannot be audited; return warnings (list of str) for the rest."""
        warnings = []
        o = self.outcomes
        _unique(o.patient_id, "outcomes")
        if not np.isfinite(o.time).all() or (o.time < 0).any():
            raise InputError("outcomes: every time must be a finite number >= 0")
        if not np.isin(o.event, [0, 1]).all():
            raise InputError("outcomes: every event must be 0 (censored) or 1 (event)")
        known = set(o.patient_id)

        r = self.risk
        _unique(r.patient_id, "risk")
        if not np.isfinite(r.risk).all():
            raise InputError(f"risk: {int((~np.isfinite(r.risk)).sum())} risk scores are not finite numbers")
        _subset(r.patient_id, known, "risk", "outcomes")
        no_risk = len(known) - len(set(r.patient_id))
        if no_risk:
            warnings.append(f"{no_risk} of {len(known)} patients with an outcome have no risk score; check E's first "
                            f"question uses every patient with an outcome, the other tests the {len(r.patient_id)} "
                            f"with a risk score")

        types = None
        for k, rd in enumerate(self.rounds):
            R, n = len(rd.tissue_types), len(rd.patient_ids)
            if len(set(rd.tissue_types)) != R:
                raise InputError(f"round {k}: tissue types repeat: {rd.tissue_types}")
            if rd.coalition_risks.shape != (2 ** R, n):
                raise InputError(f"round {k}: the coalition table has shape {rd.coalition_risks.shape}; with {R} "
                                 f"tissue types and {n} patients it must be ({2 ** R}, {n}), one row per combination "
                                 f"of kept tissue types ({BIT_ORDER})")
            if types is None:
                types = rd.tissue_types
            elif rd.tissue_types != types:
                raise InputError(f"round {k} lists the tissue types as {rd.tissue_types}, round 0 as {types}; every "
                                 f"round must use one order, the order of the table's bits ({BIT_ORDER})")
            if not np.isfinite(rd.coalition_risks).all():
                raise InputError(f"round {k}: the coalition table has values that are not finite numbers")
            if rd.weights is not None and rd.weights.shape != (R,):
                raise InputError(f"round {k}: {rd.weights.size} weights for {R} tissue types")
            if rd.weights is not None and (not np.isfinite(rd.weights).all() or (rd.weights < 0).any()
                                           or rd.weights.sum() <= 0):
                raise InputError(f"round {k}: the weights must be finite and not negative, with a positive sum "
                                 f"(got {rd.weights.tolist()})")
            _unique(rd.patient_ids, f"round {k}")
            _subset(rd.patient_ids, known, f"round {k}", "outcomes")
        if self.rounds and len({rd.weights is None for rd in self.rounds}) > 1:
            raise InputError("some rounds state tissue-type weights and others do not; give them for all or none")
        if self.rounds:
            covered = set().union(*(set(rd.patient_ids) for rd in self.rounds))
            if len(covered) < len(known):
                warnings.append(f"coalition tables: {len(known) - len(covered)} of {len(known)} patients are in no "
                                f"round; check I uses the {len(covered)} that are")

        names = [f.name for f in self.families]
        if len(set(names)) != len(names):
            raise InputError(f"feature families need distinct names: {names}")
        for f in self.families:
            if f.explain_with is not None and (f.explain_with == f.name or f.explain_with not in names):
                raise InputError(f"family '{f.name}': explain_with '{f.explain_with}' must name another family "
                                 f"(families: {names})")
            if f.control is not None and f.control not in f.features():
                raise InputError(f"family '{f.name}': control feature '{f.control}' is not one of its columns")
        tables = [(f"family '{f.name}'", f.table) for f in self.families]
        if self.clinical is not None:
            tables.append(("clinical", self.clinical))
        for label, t in tables:
            if "patient_id" not in t.columns:
                raise InputError(f"{label}: no patient_id column")
            ids = _ids(t["patient_id"])
            _unique(ids, label)
            _subset(ids, known, label, "outcomes")
            if t.shape[1] < 2:
                raise InputError(f"{label}: no columns besides patient_id")
            miss = len(known - set(ids))
            if miss:
                warnings.append(f"{label} has no row for {miss} of {len(known)} patients; the checks that use it "
                                f"run on the {len(known) - miss} that have one")
        for f in self.families:
            bad = [c for c in f.features() if not pd.api.types.is_numeric_dtype(f.table[c])]
            if bad:
                raise InputError(f"family '{f.name}': feature columns must be numbers; not numeric: {bad}")
        return warnings


def _unique(ids, label):
    ids = pd.Index(ids)
    if ids.has_duplicates:
        raise InputError(f"{label}: {int(ids.duplicated().sum())} patient ids appear more than once")


def _subset(ids, known, label, other):
    extra = set(_ids(ids)) - known
    if extra:
        show = ", ".join(sorted(extra)[:3])
        raise InputError(f"{len(extra)} patient ids in {label} are not in {other} (e.g. {show})")


def coalition_table_from_function(score, patient_ids, tissue_types):
    """Build the coalition table by calling score(patient_ids, kept_tissue_types) once per combination."""
    patient_ids, R = _ids(patient_ids), len(tissue_types)
    v = np.empty((2 ** R, len(patient_ids)))
    for mask in range(2 ** R):
        kept = [tissue_types[r] for r in range(R) if mask >> r & 1]
        out = np.asarray(score(patient_ids, kept), dtype=float)
        if out.shape != (len(patient_ids),):
            raise InputError(f"score() returned shape {out.shape} for kept={kept}; expected ({len(patient_ids)},)")
        v[mask] = out
    return v


def _load_round(path):
    d = np.load(path, allow_pickle=False)
    for key in ("patient_ids", "coalition_risks", "tissue_types"):
        if key not in d:
            raise InputError(f"{Path(path).name}: missing array '{key}'")
    try:
        arrays = {k: d[k] for k in d.files}
    except ValueError as err:
        raise InputError(f"{Path(path).name}: an array holds Python objects ({err}). Save numbers or text only; when "
                         f"the model states no weights, omit the weights key (np.savez(..., weights=None) stores "
                         f"an object)") from None
    w = arrays.get("weights")
    w = w if w is not None and w.shape != () else None
    return CoalitionRound(list(arrays["tissue_types"]), arrays["patient_ids"], arrays["coalition_risks"], w)


def load_inputs(config, base_dir):
    """Read the tables a config names (paths relative to base_dir; CSV or Parquet; rounds as a glob of .npz)."""
    base = Path(base_dir)
    for key in ("outcomes", "risk"):
        if key not in config:
            raise InputError(f"config: '{key}' is required")
    outcomes = Outcomes.from_frame(_read_table(base / config["outcomes"]))
    groups = dict(zip(outcomes.patient_id, outcomes.group)) if outcomes.group is not None else None
    risk = Risk.from_frame(_read_table(base / config["risk"]), groups)
    rounds = []
    if config.get("rounds"):
        files = sorted(base.glob(config["rounds"]))
        if not files:
            raise InputError(f"rounds: no file matches '{config['rounds']}' (relative to {base})")
        rounds = [_load_round(p) for p in files]
    families = [FeatureFamily(f["name"], _read_table(base / f["path"]), bool(f.get("primary", False)),
                              bool(f.get("use_in_r", False)), f.get("explain_with"), f.get("control"))
                for f in config.get("families", [])]
    clinical = _read_table(base / config["clinical"]) if config.get("clinical") else None
    return AuditInputs(outcomes, risk, rounds, families, clinical)
