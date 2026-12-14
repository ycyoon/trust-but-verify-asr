"""Generative DST helpers . Same input/target format for training (gold text)
and evaluation (user turns replaced by a system's ASR outputs)."""
import re


def flat_state(meta):
    """SpokenWOZ metadata -> sorted 'domain-slot=value' strings (same rule as the manifests)."""
    out = []
    if isinstance(meta, dict):
        for dom, v in meta.items:
            for part in ("semi", "book"):
                for slot, val in (v.get(part) or {}).items:
                    if isinstance(val, str) and val.strip:
                        out.append(f"{dom}-{slot}={norm_val(val)}")
    return sorted(set(out))


def norm_val(v):
    return re.sub(r"\s+", " ", v.strip.lower)


def state_from_str(s):
    """'a=b; c=d' -> set of 'a=b' (values normalized). 'none' / '' -> empty set."""
    s = s.strip
    if not s or s == "none":
        return set
    out = set
    for kv in s.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            out.add(f"{k.strip}={norm_val(v)}")
    return out


def target(state_set):
    return "; ".join(sorted(state_set)) if state_set else "none"


def source(turns):
    """turns: [(role 'system'|'user', text)] up to and including the current user turn."""
    return " ".join(f"{r}: {t}" for r, t in turns)
