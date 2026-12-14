"""Pass rules of the IER audit for the pan-carcinoma extension (design decision 13). Frozen before the first curve
point (git tag pancan-rules-frozen); never changed to make a check pass. Since 2026-12-14 they live in the ier_audit
package (ier_audit/rules.py, same code); this module re-exports them so the paper's scripts keep working.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ier_audit.rules import (_rho, curve_pass, e_check, faithful, perm_p_spearman, prognostic,  # noqa: E402,F401
                             r_differs, r_predictable)
