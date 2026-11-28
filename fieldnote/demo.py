"""An explicitly fictional editorial project using one credited public-domain photograph."""

from importlib.resources import files


def seed(book):
    common = {
        "title": "Cover print format",
        "source": "Editorial meeting · Issue 04",
        "role": "owner",
    }
    old = book.remember(
        **common,
        quote="Print the flight issue cover in A4.",
        context="Print the flight issue cover in A4. Use the archive portrait on the opening spread.",
        at="2025-05-06T09:00:00Z",
    )
    book.remember(
        **common,
        quote="Use A5 for the flight issue cover.",
        context="The pocket edition is approved. Use A5 for the flight issue cover. Keep the portrait full bleed.",
        replaces=old["id"],
        at="2025-05-09T10:00:00Z",
    )
    book.remember(
        title="Caption credits",
        source="Editorial meeting · Issue 04",
        role="owner",
        quote="Place the photo credit directly below each caption.",
        at="2025-05-10T11:00:00Z",
    )
    book.remember(
        title="Flight portrait",
        source="NASA photograph via scikit-image",
        role="reference",
        quote="Eileen Collins in an orange flight suit, with a shuttle model in the background.",
        context="Image description: Eileen Collins in an orange flight suit, with a shuttle model in the background.",
        image=files("fieldnote").joinpath("assets/astronaut.png").read_bytes(),
        at="2025-05-12T11:00:00Z",
    )
