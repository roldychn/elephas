"""Agent tools. The caller supplies its own visible turn and judges durability."""

from mcp.server.fastmcp import FastMCP, Image

from .retention import is_private
from .server import decode_image


def start(book, engine=None):
    mcp = FastMCP("Fieldnote")

    @mcp.tool()
    def remember(
        title: str, quote: str, message: str, source: str, replaces: str | None = None
    ) -> dict:
        """Record a reusable owner decision, quoting their actual words. Pass the complete user message
        as message, a session/turn label as source, and the previous receipt for an explicit correction.
        Keep temporary requests and quoted third-party preferences in the conversation. Respect opt-outs."""
        if is_private(message):
            raise ValueError("This message excludes retention")
        return book.remember(
            title=title, quote=quote, context=message, source=source, replaces=replaces
        )

    @mcp.tool()
    def recall(
        query: str, owner_only: bool = True, as_of: str | None = None
    ) -> list[dict]:
        """Return source candidates. Check the actual quote, speaker, date and scope before answering."""
        return book.search(
            query,
            scope="owner" if owner_only else "all",
            as_of=as_of,
            limit=8,
            engine=engine,
        )

    @mcp.tool()
    def revisions(receipt: str) -> list[dict]:
        """Trace the selected memory back to its original evidence and forward to the latest correction."""
        return book.history(receipt)

    @mcp.tool()
    def attach_image(
        title: str, description: str, source: str, image_base64: str
    ) -> dict:
        """Save an explicitly shareable, client-supplied PNG/JPEG/WebP attachment. Respect the user's opt-out.
        Label the caption as a reference. Preserve the exact original bytes."""
        return book.remember(
            title=title,
            quote=description,
            source=source,
            role="reference",
            image=decode_image(image_base64),
        )

    @mcp.tool()
    def find_images(description: str) -> list[dict]:
        """Find images by caption or, with the Blackwell backend, by visible content."""
        return book.search(description, scope="images", limit=5, engine=engine)

    @mcp.tool()
    def original_image(receipt: str) -> Image:
        """Return the original bytes for an image receipt from this notebook."""
        mime, data = book.asset(receipt)
        return Image(data=data, format=mime.split("/", 1)[1])

    mcp.run(transport="stdio")
