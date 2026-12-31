import pytest
from formparse.formula import Formula, FormulaRuntimeError


def test_fractional_powers_require_real_results():
    with pytest.raises(FormulaRuntimeError):
        Formula("(-2)**0.5").eval()
    assert Formula("(-2)**3").eval() == -8
    assert Formula("4**0.5").eval() == 2
