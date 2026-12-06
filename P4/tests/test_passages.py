import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from passages import section_blocks

BLOCKS = [
    ("h2", "Management"),
    ("p", "Thoroughly decontaminate tools for one minute with:"),
    ("li", "2.75 tablespoons Alconox in one gallon of water, or"),
    ("li", "14 dry ounces of trisodium phosphate in one gallon of water."),
    ("h3", "Use reflective mulch"),
    ("p", "Reflective mulch repels whiteflies."),
    ("h3", "Disease management for homeowners"),
    ("p", "Neem or insecticidal soaps can reduce whiteflies."),
    ("h2", "References"),
]


def test_list_joins_its_lead_in():
    kept = section_blocks(BLOCKS, "Management", "References", labels=("Disease management for",))
    assert kept[0] == ("Thoroughly decontaminate tools for one minute with: 2.75 tablespoons Alconox in one "
                       "gallon of water, or 14 dry ounces of trisodium phosphate in one gallon of water.")


def test_action_heading_stays_and_label_joins_the_next_block():
    kept = section_blocks(BLOCKS, "Management", "References", labels=("Disease management for",))
    assert "Use reflective mulch" in kept
    assert "Disease management for homeowners" not in kept
    assert kept[-1] == "Disease management for homeowners: Neem or insecticidal soaps can reduce whiteflies."
