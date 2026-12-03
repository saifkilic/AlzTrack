"""backend/app/services/validation.py: reuses ml/src/validation.py at inference time (no second copy of the rules)."""
from . import scoring as _scoring  # noqa: F401  (puts ml/src on sys.path)
import validation as _ml_validation

validate_visit_inputs = _ml_validation.validate_visit_inputs
validate_scan_path = _ml_validation.validate_scan_path
check_feature_ranges = _ml_validation.check_feature_ranges
normalize_sex = _ml_validation.normalize_sex
ValidationResult = _ml_validation.ValidationResult
