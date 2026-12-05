"""Canonical registry and attribution parser/validator for HEE harnesses and LLM models.

Two valid submission forms:
  1. Pure human: `agent: human` (no `harness` / `model`).
  2. AI-assisted: `harness` + `model` comma-separated, up to 3 paired entries
     (e.g. `harness: codex` and `model: gpt-5.5`).

`model` supports three semantics:
  - Concrete model slug (e.g. `gpt-6.2-astra`) -> credited on both harness and model boards.
  - `none` -> non-LLM harness only (`llm: false` in `registry.json`, e.g. `hee-baseline`).
  - `undisclosed` -> model-opaque harness only (`model_opaque: true`, e.g. `dot`).
    Credited on the harness board only, never on the AI models board.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,47}$")
RESERVED_MODELS = ("none", "undisclosed")
_QUALIFIER_RE = re.compile(
    r"\s*\((?:ai[- ]assisted|human[- ](?:assisted|guided)|assisted|hee challenger[^)]*)\)\s*$",
    re.IGNORECASE,
)
_PAREN_MODEL_RE = re.compile(r"^([^(]+?)\s*\(([^()]+)\)$")
_HUMAN_TOKENS = {"human", "pure human", "hand computation"}
_BAD_VALUES = {"", "?", "tbd", "n/a", "none", "null", "unknown", "model or human"}

FORMS_HINT = (
    "use either 'agent: human' (if no AI was used) or separate 'harness' and 'model' fields "
    "(e.g. harness: \"codex\", model: \"gpt-5.5\"; or HARNESS = \"codex\", MODEL = \"gpt-5.5\")"
)


def model_key(name: str) -> str:
    """Case- and separator-insensitive key so `'OpenAI Dot'` and `'openai-dot'` normalize identically."""
    return re.sub(r"[\s._-]+", "", (name or "").strip().lower())


@lru_cache(maxsize=1)
def load_registry() -> Dict[str, Any]:
    path = Path(__file__).with_name("registry.json")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _lookup_tables() -> Tuple[Dict[str, str], Dict[str, str], frozenset]:
    reg = load_registry()
    h_map: Dict[str, str] = {}
    for slug, info in reg.get("harnesses", {}).items():
        for raw in (slug, info.get("label", ""), *info.get("aliases", ())):
            k = model_key(raw)
            if k:
                h_map[k] = slug
    m_map: Dict[str, str] = {}
    for slug, info in reg.get("models", {}).items():
        for raw in (slug, info.get("label", ""), *info.get("aliases", ())):
            k = model_key(raw)
            if k:
                m_map[k] = slug
    fams = frozenset(model_key(f) for f in reg.get("families", ()) if model_key(f))
    return h_map, m_map, fams


def canonical(kind: str, raw: str) -> Tuple[str, bool]:
    """Normalize a harness or model name via `registry.json` -> `(slug_or_clean, known)`."""
    h_map, m_map, _ = _lookup_tables()
    clean = _QUALIFIER_RE.sub("", (raw or "").strip()).strip()
    if not clean:
        return "", False
    table = h_map if kind == "harness" else m_map
    k = model_key(clean)
    if k in table:
        return table[k], True
    return clean, False


def harness_info(slug: str) -> Dict[str, Any]:
    return dict(load_registry().get("harnesses", {}).get(slug, {}))


def model_info(slug: str) -> Dict[str, Any]:
    return dict(load_registry().get("models", {}).get(slug, {}))


def is_non_llm_harness(slug: str) -> bool:
    return harness_info(slug).get("llm") is False


def is_model_opaque_harness(slug: str) -> bool:
    return harness_info(slug).get("model_opaque") is True


def documented_model(slug: str) -> str:
    return str(harness_info(slug).get("documented_model", "") or "")


def is_family_name(raw: str) -> bool:
    _, _, fams = _lookup_tables()
    k = model_key(raw)
    return bool(k and k in fams)


def is_scored_model(model: str) -> bool:
    m = (model or "").strip().lower()
    return bool(m) and m not in RESERVED_MODELS and m not in _HUMAN_TOKENS


@dataclass(frozen=True)
class Attribution:
    human: bool
    harnesses: Tuple[str, ...] = ()
    models: Tuple[str, ...] = ()
    legacy: str = ""

    @property
    def pairs(self) -> Tuple[Tuple[str, str], ...]:
        return tuple(zip(self.harnesses, self.models))

    @property
    def is_ai(self) -> bool:
        if self.human:
            return False
        if self.pairs:
            return True
        return False

    @property
    def scored_models(self) -> List[str]:
        return [m for _, m in self.pairs if is_scored_model(m)]

    @property
    def scored_harnesses(self) -> List[str]:
        return [h for h, _ in self.pairs if h]

    def display(self) -> str:
        if self.human:
            return "human"
        if self.pairs:
            parts = []
            for h, m in self.pairs:
                if h and m:
                    parts.append(f"{h}/{m}")
                elif h:
                    parts.append(h)
                elif m:
                    parts.append(m)
            return " + ".join(parts)
        return self.legacy

    def badges(self) -> List[str]:
        if self.human:
            return ["human"]
        if not self.pairs:
            return []
        out: List[str] = []
        for h, m in self.pairs:
            if h and m and h.lower() != m.lower():
                out.append(f"{h}/{m}")
            else:
                out.append(m or h)
        return out


def _get_ci(fields: Mapping[str, Any], name: str) -> Any:
    for k in (name, name.upper(), name.lower()):
        if k in fields and fields[k] is not None:
            return fields[k]
    return ""


def _parse_legacy_agent(agent: str) -> Attribution:
    """Parse a legacy single-string `agent` value into an `Attribution`."""
    raw = (agent or "").strip()
    if not raw:
        return Attribution(human=False, legacy="")
    low = raw.lower()
    if low in _HUMAN_TOKENS or low == "none" or low.startswith("computer search"):
        return Attribution(human=(low in _HUMAN_TOKENS), legacy=raw)

    if "(hee challenger" in low:
        before = raw.split("(", 1)[0].strip()
        h_slug, h_known = canonical("harness", before)
        if h_known and is_non_llm_harness(h_slug):
            return Attribution(human=False, harnesses=(h_slug,), models=("none",), legacy=raw)
        m_slug, _ = canonical("model", before)
        return Attribution(human=False, harnesses=("hee-challenger",), models=(m_slug or before,), legacy=raw)

    harnesses: List[str] = []
    models: List[str] = []
    for part in raw.split("+"):
        tok = _QUALIFIER_RE.sub("", part.strip()).strip()
        if not tok:
            continue
        tlow = tok.lower()
        if tlow in _HUMAN_TOKENS or tlow == "none" or tlow.startswith("computer search"):
            continue
        if "/" in tok:
            h_raw, m_raw = [s.strip() for s in tok.split("/", 1)]
        else:
            pm = _PAREN_MODEL_RE.match(tok)
            if pm:
                h_raw, m_raw = pm.group(1).strip(), pm.group(2).strip()
            else:
                h_raw, m_raw = "", tok

        # Bare known harness (e.g. "OpenAI Dot (AI-assisted)", "OpenAI Codex", "hee-baseline")
        if not h_raw:
            h_cand, h_known = canonical("harness", m_raw)
            if h_known:
                if is_non_llm_harness(h_cand):
                    harnesses.append(h_cand)
                    models.append("none")
                    continue
                if is_model_opaque_harness(h_cand):
                    harnesses.append(h_cand)
                    models.append("undisclosed")
                    continue
                harnesses.append(h_cand)
                models.append("")
                continue
            m_cand, _ = canonical("model", m_raw)
            harnesses.append("")
            models.append(m_cand)
            continue

        h_slug, _ = canonical("harness", h_raw)
        # If the model position actually names an opaque harness (e.g. "chatgpt/openai-dot")
        mh_cand, mh_known = canonical("harness", m_raw)
        if mh_known and is_model_opaque_harness(mh_cand):
            harnesses.append(mh_cand)
            models.append("undisclosed")
            continue
        if mh_known and is_non_llm_harness(mh_cand):
            harnesses.append(mh_cand)
            models.append("none")
            continue

        m_low = m_raw.lower()
        if m_low in RESERVED_MODELS:
            m_slug = m_low
        else:
            m_slug, _ = canonical("model", m_raw)
        harnesses.append(h_slug)
        models.append(m_slug)

    return Attribution(human=False, harnesses=tuple(harnesses), models=tuple(models), legacy=raw)


def _split_csv(raw: str) -> List[str]:
    return [p.strip() for p in raw.split(",")]


def read_attribution(fields: Mapping[str, Any]) -> Attribution:
    """Read attribution from a dict/header containing `harness`+`model` or legacy `agent`."""
    raw_h = _get_ci(fields, "harness")
    raw_m = _get_ci(fields, "model")
    raw_a = _get_ci(fields, "agent")
    h_str = raw_h.strip() if isinstance(raw_h, str) else ""
    m_str = raw_m.strip() if isinstance(raw_m, str) else ""
    a_str = raw_a.strip() if isinstance(raw_a, str) else ""

    if h_str or m_str:
        if a_str:
            raise ValueError(f"cannot mix 'agent' with 'harness'/'model'; {FORMS_HINT}.")
        h_parts = [p for p in _split_csv(h_str) if p] if h_str else []
        m_parts = [p for p in _split_csv(m_str) if p] if m_str else []
        n = max(len(h_parts), len(m_parts))
        hs: List[str] = []
        ms: List[str] = []
        for i in range(n):
            hi = h_parts[i] if i < len(h_parts) else ""
            mi = m_parts[i] if i < len(m_parts) else ""
            h_slug, _ = canonical("harness", hi) if hi else ("", False)
            if mi.lower() in RESERVED_MODELS:
                m_slug = mi.lower()
            else:
                m_slug, _ = canonical("model", mi) if mi else ("", False)
            hs.append(h_slug)
            ms.append(m_slug)
        return Attribution(human=False, harnesses=tuple(hs), models=tuple(ms), legacy="")

    if a_str:
        return _parse_legacy_agent(a_str)
    return Attribution(human=False, harnesses=(), models=(), legacy="")


def _check_line_field(val: Any, name: str, where: str) -> str:
    if val == "" or val is None:
        return ""
    if not isinstance(val, str):
        raise ValueError(f"{where}: '{name}' must be a string; {FORMS_HINT}.")
    clean = val.strip()
    if "\n" in clean or "\r" in clean or len(clean) > 120:
        raise ValueError(f"{where}: '{name}' must be a single line of at most 120 characters.")
    return clean


def check_attribution(
    fields: Mapping[str, Any],
    where: str,
    historical: bool = False,
    strict: bool = False,
) -> Tuple[Attribution, List[str]]:
    """Validate attribution fields (`agent: human` OR `harness` + `model`). Returns `(Attribution, warnings)`."""
    if historical:
        try:
            return read_attribution(fields), []
        except ValueError:
            raw_a = str(_get_ci(fields, "agent") or "").strip()
            return Attribution(human=False, legacy=raw_a), []

    h_str = _check_line_field(_get_ci(fields, "harness"), "harness", where)
    m_str = _check_line_field(_get_ci(fields, "model"), "model", where)
    a_str = _check_line_field(_get_ci(fields, "agent"), "agent", where)

    warnings: List[str] = []

    if (h_str or m_str) and a_str:
        raise ValueError(f"{where}: cannot set both 'agent' and 'harness'/'model'; {FORMS_HINT}.")

    # Form A: pure human (`agent: human`)
    if a_str and not h_str and not m_str:
        low = a_str.lower()
        if low == "human":
            return Attribution(human=True, harnesses=(), models=(), legacy="human"), warnings
        if "(hee challenger" in low:
            return _parse_legacy_agent(a_str), warnings
        if low in _BAD_VALUES or "todo" in low:
            raise ValueError(f"{where}: invalid attribution {a_str!r}; {FORMS_HINT}.")
        parts = [p.strip() for p in a_str.split("+") if p.strip()]
        if not parts or len(parts) > 3:
            raise ValueError(f"{where}: attribution may list at most 3 entries; {FORMS_HINT}.")
        if strict:
            raise ValueError(
                f"{where}: legacy 'agent' string {a_str!r} is not accepted for new submissions; {FORMS_HINT}."
            )
        return _parse_legacy_agent(a_str), warnings

    # Form B: separate `harness` and `model`
    if h_str or m_str:
        if not h_str or not m_str:
            raise ValueError(f"{where}: both 'harness' and 'model' are required together; {FORMS_HINT}.")
        for fname, val in (("harness", h_str), ("model", m_str)):
            if "/" in val or "+" in val:
                raise ValueError(
                    f"{where}: '{fname}' must not contain '/' or '+' (use comma-separated slugs); {FORMS_HINT}."
                )
        h_raws = _split_csv(h_str)
        m_raws = _split_csv(m_str)
        if any(not p for p in h_raws) or any(not p for p in m_raws):
            raise ValueError(f"{where}: empty item in comma-separated 'harness'/'model'; {FORMS_HINT}.")
        if len(h_raws) > 3 or len(m_raws) > 3:
            raise ValueError(f"{where}: at most 3 comma-separated entries are allowed in 'harness' and 'model'.")
        if len(h_raws) != len(m_raws):
            raise ValueError(
                f"{where}: 'harness' ({len(h_raws)}) and 'model' ({len(m_raws)}) must have the same number of "
                f"comma-separated entries (paired by position); {FORMS_HINT}."
            )

        hs: List[str] = []
        ms: List[str] = []
        for h_raw, m_raw in zip(h_raws, m_raws):
            h_low = h_raw.lower()
            if h_low in _BAD_VALUES or "todo" in h_low:
                raise ValueError(f"{where}: invalid harness {h_raw!r}; {FORMS_HINT}.")
            h_slug, h_known = canonical("harness", h_raw)
            if not SLUG_RE.fullmatch(h_slug):
                raise ValueError(
                    f"{where}: harness {h_raw!r} must be a lowercase slug matching `^[a-z0-9][a-z0-9._-]{{1,47}}$`; {FORMS_HINT}."
                )
            if strict and not h_known:
                warnings.append(f"{where}: unknown harness `{h_slug}` — consider adding it to `hee/registry.json`.")

            # Check reserved `none` / `undisclosed` BEFORE `_BAD_VALUES` and `families`
            m_low = m_raw.lower()
            if m_low == "none":
                if not is_non_llm_harness(h_slug):
                    raise ValueError(
                        f"{where}: model 'none' is only valid for non-LLM harnesses (`llm: false` in hee/registry.json, "
                        f"such as 'hee-baseline'), not {h_slug!r}; {FORMS_HINT}."
                    )
                hs.append(h_slug)
                ms.append("none")
                continue

            if m_low == "undisclosed":
                if not is_model_opaque_harness(h_slug):
                    raise ValueError(
                        f"{where}: model 'undisclosed' is only valid for model-opaque harnesses (`model_opaque: true` in "
                        f"hee/registry.json, such as 'dot'); {h_slug!r} exposes its concrete model, so name it; {FORMS_HINT}."
                    )
                hs.append(h_slug)
                ms.append("undisclosed")
                continue

            if m_low in _BAD_VALUES or "todo" in m_low:
                raise ValueError(f"{where}: invalid model {m_raw!r}; {FORMS_HINT}.")
            m_slug, m_known = canonical("model", m_raw)
            if is_family_name(m_raw) or is_family_name(m_slug) or len(model_key(m_slug)) < 2:
                raise ValueError(
                    f"{where}: model {m_raw!r} is a family or harness name; specify the concrete model slug; {FORMS_HINT}."
                )
            if not SLUG_RE.fullmatch(m_slug):
                raise ValueError(
                    f"{where}: model {m_raw!r} must be a lowercase slug matching `^[a-z0-9][a-z0-9._-]{{1,47}}$`; {FORMS_HINT}."
                )
            if strict and not m_known:
                if not any(ch.isdigit() or ch == "-" for ch in m_slug):
                    raise ValueError(
                        f"{where}: unknown model {m_slug!r} must include a version/variant (digit or hyphen) to avoid "
                        f"bare family names; {FORMS_HINT}."
                    )
                warnings.append(f"{where}: unknown model `{m_slug}` — consider adding it to `hee/registry.json`.")

            hs.append(h_slug)
            ms.append(m_slug)

        return Attribution(human=False, harnesses=tuple(hs), models=tuple(ms), legacy=""), warnings

    # Neither form present
    raise ValueError(f"{where}: missing attribution; {FORMS_HINT}.")


def registry_summary_for_site() -> Dict[str, Any]:
    """Minimal registry metadata embedded into `site.py` for display labels and opaque-model notes."""
    reg = load_registry()
    out_h: Dict[str, Dict[str, Any]] = {}
    for slug, info in reg.get("harnesses", {}).items():
        row: Dict[str, Any] = {}
        if info.get("label"):
            row["label"] = info["label"]
        if info.get("model_opaque"):
            row["model_opaque"] = True
        if info.get("documented_model"):
            row["documented_model"] = info["documented_model"]
        if info.get("llm") is False:
            row["llm"] = False
        if row:
            out_h[slug] = row
    return {"harnesses": out_h}
