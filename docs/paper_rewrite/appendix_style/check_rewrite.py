"""Check a rewritten appendix section against the old one: labels, refs, cites, figures, tables and numbers kept;
banned words in prose. Usage: python check_rewrite.py <name>   (compares <name>_old.tex and <name>_new.tex)"""
import re
import sys
from pathlib import Path

H = Path(__file__).parent


def strip_envs(t):
    """Prose only: drop table/tabular bodies and figure blocks for the word checks."""
    t = re.sub(r"\\begin\{(tabular|xltabular|tabularx)\}.*?\\end\{\1\}", " ", t, flags=re.S)
    return t


def numbers(t):
    t = t.replace("{,}", ",")
    toks = re.findall(r"(?<![A-Za-z_\\])[-+−]?\d+(?:[.,]\d+)*", t)
    out = set()
    for x in toks:
        x = x.replace("−", "-").lstrip("+").replace(",", "")
        if x.startswith("-"):
            x = x[1:]
        x = x.rstrip(".")
        if x and x not in {"0", "1", "2", "3", "4", "5"}:
            out.add(x)
    return out


def cites(t):
    keys = set()
    for m in re.findall(r"\\cite[pt]?\{([^}]*)\}", t):
        keys |= {k.strip() for k in m.split(",")}
    return keys


def check(name):
    old = open(H / f"{name}_old.tex", encoding="utf-8").read()
    new = open(H / f"{name}_new.tex", encoding="utf-8").read()
    rep = []
    for what, f in [("labels", lambda t: set(re.findall(r"\\label\{([^}]*)\}", t))),
                    ("refs", lambda t: set(re.findall(r"\\(?:eq)?ref\{([^}]*)\}", t))),
                    ("cites", cites),
                    ("graphics", lambda t: set(re.findall(r"\\includegraphics[^\n]*", t)))]:
        a, b = f(old), f(new)
        if a - b:
            rep.append(f"  MISSING {what}: {sorted(a - b)}")
        if b - a:
            rep.append(f"  NEW {what}: {sorted(b - a)}")
    for env in ["figure", "table", "xltabular", "equation", "tabular", "enumerate", "itemize"]:
        a, b = old.count("\\begin{" + env), new.count("\\begin{" + env)
        if a != b:
            rep.append(f"  env {env}: {a} -> {b}")
    miss = numbers(old) - numbers(new)
    if miss:
        rep.append(f"  numbers missing ({len(miss)}): {sorted(miss, key=lambda s: (len(s), s))[:60]}")
    prose = strip_envs(new)
    for w in [r"\bcompartments?\b", r"\blegs?\b", r"\bconcordance\b", r"\bc-index\b", r"\bnotably\b", r"\bimportantly\b",
              r"\bmoreover\b", r"\bcrucially\b", "—", "---", r"\bdelve", r"\bleverag", r"\bunderscore"]:
        n = len(re.findall(w, prose, flags=re.I if w not in [r"\bc-index\b"] else 0))
        if n:
            rep.append(f"  word {w}: {n}")
    if old.count("{") != old.count("}") or new.count("{") - new.count("}") != old.count("{") - old.count("}"):
        rep.append(f"  braces old {old.count('{')}/{old.count('}')} new {new.count('{')}/{new.count('}')}")
    print(f"{name}: words {len(old.split())} -> {len(new.split())}")
    print("\n".join(rep) if rep else "  all kept")


for n in sys.argv[1:]:
    check(n)
