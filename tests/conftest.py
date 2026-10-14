from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def cars_csv() -> Path:
    """60-row synthetic car price dataset with some missing mileage."""
    return FIXTURES / "cars_small.csv"
