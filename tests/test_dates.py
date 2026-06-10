"""Tests dates relatives Indeed → ISO (SPEC §5.3) — sans données sources."""
from datetime import date

from cartoia.ingest.dates import parse_relative_date

SCAN = date(2026, 6, 9)


def test_il_y_a_n_jours():
    assert parse_relative_date("il y a 7 jours", SCAN) == ("2026-06-02", "approx")


def test_il_y_a_1_jour_singulier():
    assert parse_relative_date("il y a 1 jour", SCAN) == ("2026-06-08", "approx")


def test_floor30():
    assert parse_relative_date("il y a 30+ jours", SCAN) == ("2026-05-10", "floor30")


def test_publie_a_l_instant():
    assert parse_relative_date("Publié à l'instant", SCAN) == ("2026-06-09", "approx")
    assert parse_relative_date("Publié à l’instant", SCAN) == ("2026-06-09", "approx")


def test_aujourd_hui():
    assert parse_relative_date("Aujourd'hui", SCAN) == ("2026-06-09", "approx")


def test_non_reconnu():
    assert parse_relative_date("hier", SCAN) == (None, None)
    assert parse_relative_date("", SCAN) == (None, None)
    assert parse_relative_date(None, SCAN) == (None, None)
