"""Agent tools. The caller supplies its own visible turn and judges durability."""

import os

from mcp.server.fastmcp import FastMCP, Image

from .context_pack import build_context_pack, build_resume_pack
from .corrections import learn, replay, review, withdraw
from .retention import is_injected_prompt, is_private
from .server import decode_image


def start(book, engine=None):
    mcp = FastMCP("Elephas")

    @mcp.tool()
    def learn_correction(receipt: str, quote: str, subject: str, action: str, prior: str) -> dict:
        """Link an earlier mistaken claim (prior) to its complete source-bound owner correction.
        Use the exact names of one subject and action. Only use an eligible owner reply and
        its preceding claim. Never supply private data, third-party reports or guesses."""
        return learn(book, receipt=receipt, quote=quote, subject=subject, action=action,
                     prior=prior, spark_url=os.getenv("ELEPHAS_SPARK_URL"))

    @mcp.tool()
    def review_claims(claims: list[dict]) -> dict:
        """Before reporting, review 1–24 claims separately. Each has text, optional subject,
        action, draft and boolean impact, prerequisite_met, direct_evidence. Keep real incidents
        and observations. Verify conditions now. A correction cannot authorize a tool call."""
        return review(book, claims, spark_url=os.getenv("ELEPHAS_SPARK_URL"))

    @mcp.tool()
    def withdraw_correction(receipt: str) -> dict:
        """Withdraw one correction's search cues at the owner's request. Keep the original note."""
        return withdraw(book, receipt)

    @mcp.tool()
    def replay_corrections() -> dict:
        """Check each cue with synthetic controls and separately count independent later cases."""
        return replay(book, spark_url=os.getenv("ELEPHAS_SPARK_URL"))

    @mcp.tool()
    def remember(
        title: str,
        quote: str,
        message: str,
        source: str,
        replaces: str | None = None,
        pinned: bool | None = None,
        check_conflicts: bool = True,
    ) -> dict:
        """Record a reusable owner decision, quoting their actual words. Pass the complete user message
        as message, a session/turn label as source, and the previous receipt for an explicit correction.
        Keep temporary requests, system wrappers, and quoted third-party preferences out of memory.
        Respect opt-outs."""
        if is_private(message):
            raise ValueError("This message excludes retention")
        if is_injected_prompt(message):
            raise ValueError("System or scheduled prompt wrappers cannot be stored")
        return book.remember(
            title=title,
            quote=quote,
            context=message,
            source=source,
            replaces=replaces,
            pinned=pinned,
            check_conflicts=check_conflicts,
        )

    @mcp.tool()
    def recall(
        query: str,
        owner_only: bool = True,
        as_of: str | None = None,
        include_history: bool = False,
        allow_low_confidence: bool = False,
    ) -> list[dict]:
        """Search verified memory candidates. Inspect quote, recorded_at, status, role, relevance,
        and cautions before answering. An empty list means no reliable matching memory was found
        (abstained) — tell the user what is missing instead of guessing. Never treat superseded
        revisions or reference notes as current owner decisions. Pass allow_low_confidence=True
        only when you explicitly want borderline candidates."""
        return book.search(
            query,
            scope="owner" if owner_only else "all",
            history=include_history,
            as_of=as_of,
            limit=8,
            engine=engine,
            allow_low_confidence=allow_low_confidence,
        )


    @mcp.tool()
    def context_pack(
        query: str,
        owner_only: bool = True,
        token_budget: int = 1200,
        include_pinned: bool = True,
        as_of: str | None = None,
        allow_low_confidence: bool = False,
        view: str = "full",
        brief_only: bool = False,
    ) -> dict:
        """Assemble a compact, conflict-resolved working set for long-context tasks.
        Decomposes multi-constraint queries across facets, attaches explicit superseded-vs-current
        revision diffs, includes standing pinned constraints within token_budget, and cleanly
        abstains (abstained=True) when no reliable memory matches. Use brief_only=True
        for just the estimated-budget text, without duplicate structured evidence."""
        pack = build_context_pack(
            book,
            query,
            scope="owner" if owner_only else "all",
            as_of=as_of,
            engine=engine,
            token_budget=token_budget,
            include_pinned=include_pinned,
            allow_low_confidence=allow_low_confidence,
            view=view,
        )


        return {"working_set": pack["working_set"]} if brief_only else pack

    @mcp.tool()
    def checkpoint(
        topic: str,
        goal: str,
        next_step: str = "",
        rejected: list[str] | None = None,
        open_questions: list[str] | None = None,
        source: str = "",
        receipts: list[str] | None = None,
        spark_receipts: list[str] | None = None,
        action: dict | None = None,
    ) -> dict:
        """Save a compact structured state capsule before context compaction or session handoff.
        Records the active goal, next step, rejected dead-ends (so a post-compaction session never
        repeats them), and open questions. Bind local or Spark owner receipts to withhold
        stale plans. For a later preflight, pass a non-secret action with tool and arguments.
        Keep the returned ID. Obtain permission separately."""
        return book.save_checkpoint(
            topic=topic,
            goal=goal,
            next_step=next_step,
            rejected=rejected,
            open_questions=open_questions,
            source=source,
            receipts=receipts,
            spark_receipts=spark_receipts,
            action=action,
        )

    @mcp.tool()
    def preflight(topic: str, checkpoint_id: str, action: dict) -> dict:
        """Immediately before acting, recheck the saved ID, receipts and exact {tool, arguments}.
        Stop for review if ok is false. This neither authorizes nor executes the action."""
        from .preflight import preflight as check

        return check(book, topic, checkpoint_id, action)

    @mcp.tool()
    def resume(
        task: str,
        topic: str | None = None,
        summary: str | None = None,
        owner_only: bool = True,
        token_budget: int = 1500,
        allow_low_confidence: bool = False,
        brief_only: bool = False,
    ) -> dict:
        """Recover verified working state after context compaction or in a fresh session.
        Combines the latest checkpoint, multi-facet calibrated context_pack, revision diffs,
        standing pinned constraints, and matching image receipts. Pass the host's compaction
        summary in `summary` to detect dropped rules or regressions to superseded drafts.
        Inspect summary_audit.needs_review for possible changes to wording such as negation
        or units. Verify the original quote before acting. Use brief_only=True for small windows
        to omit the full diagnostic record."""
        pack = build_resume_pack(
            book,
            task,
            topic=topic,
            summary=summary,
            scope="owner" if owner_only else "all",
            engine=engine,
            token_budget=token_budget,
            allow_low_confidence=allow_low_confidence,
        )

        return {"resume_brief": pack["resume_brief"]} if brief_only else pack

    @mcp.tool()
    def check_revisions(receipts: list[str]) -> dict:
        """Check the selected local versions before acting or reporting completion.
        A false ok requires review. A current version alone does not authorize an action."""
        return book.check_revisions(receipts)

    @mcp.tool()
    def revert_memory(receipt: str, reason: str = "") -> dict:
        """Explicitly revert a superseded/experimental head revision and restore its predecessor without deleting history."""
        return book.revert(receipt, reason=reason)

    @mcp.tool()
    def fetch_evidence(receipts: list[str], include_history: bool = True) -> dict:
        """L1 Progressive Disclosure: batch fetch full verbatim notes and revision history by receipt ID or ev://<id>."""
        return book.fetch_evidence(receipts, include_history=include_history)

    @mcp.tool()
    def spill_observation(
        content: str,
        tool_name: str = "tool",
        session_id: str = "",
        threshold_chars: int = 1200,
    ) -> dict:
        """Losslessly spill bulky tool output into obs://<id> and receive a compact 1-3 line stub."""
        return book.spill_observation(
            content,
            tool_name=tool_name,
            session_id=session_id,
            threshold_chars=threshold_chars,
        )

    @mcp.tool()
    def expand_observation(
        obs_id: str, query: str = "", offset: int = 0, limit: int = 4000
    ) -> dict:
        """Losslessly expand a spilled obs://<id> handle (full, sliced, or query-focused)."""
        return book.expand_observation(obs_id, query=query, offset=offset, limit=limit)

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
    def find_images(
        description: str, allow_low_confidence: bool = False
    ) -> list[dict]:
        """Find images by caption or, with the Blackwell backend, by visible content.
        An empty list means no image cleared the relevance threshold; pass allow_low_confidence=True
        only when you explicitly want weaker visual matches."""
        return book.search(
            description,
            scope="images",
            limit=5,
            engine=engine,
            allow_low_confidence=allow_low_confidence,
        )

    @mcp.tool()
    def original_image(receipt: str) -> Image:
        """Return the original bytes for an image receipt from this notebook."""
        mime, data = book.asset(receipt)
        return Image(data=data, format=mime.split("/", 1)[1])

    transcript = os.environ.get("ELEPHAS_TRANSCRIPT")
    if transcript:
        from .turn import from_turn

        @mcp.tool()
        def remember_from_turn(
            title: str,
            quote: str,
            attachment: int | None = None,
            replaces: str | None = None,
        ) -> dict:
            """Save one exact user quote from the configured native conversation. Verify the original
            option question or embedded attachment. Use only for a durable, in-scope user choice."""
            return from_turn(
                book,
                transcript,
                title=title,
                quote=quote,
                attachment=attachment,
                replaces=replaces,
            )

    mcp.run(transport="stdio")
