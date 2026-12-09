"""Check whether 8 border pixels of each lab photo, mostly background, predict its class, as
Noyan (2022) found for all of PlantVillage. Writes results/background_shortcut.csv."""
from pathlib import Path

from classifier import data
from classifier.diagnostics import background_shortcut

OUT = Path(__file__).parent / "results" / "background_shortcut.csv"


def main():
    df = data.load_or_make_split(data.index())
    images = data.load_images(df)
    table = background_shortcut(images, df["label"].to_numpy(), df["split"].to_numpy())
    OUT.parent.mkdir(exist_ok=True)
    table.to_csv(OUT, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
