"""Only invented owner statements and incidents. No external services needed."""

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from test_spark_verify import BASE, evidence, replies

from elephas import spark
from elephas.capture import audit_draft, propose
from elephas.cli import main
from elephas.corrections import (
    known_split,
    learn,
    replay,
    review,
    review_lines,
    stage,
    withdraw,
)
from elephas.store import Notebook, detect_symbolic_conflict

QUOTE = "星港发布需要我先批准，沙盒除外。"
PRIOR = "星港发布提示队列冻结，按钮灰色，构建可能已失效。"
CLAIM = "星港发布一直失败，重新构建吗？"
DATA = dict(quote=QUOTE, prior=PRIOR, subject="星港", action="发布")
SCOPE = dict(subject="星港", action="发布")


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "db.sqlite"
        self.book = Notebook(self.path)
        self.id = self.note()

    def note(self, quote=QUOTE, source="turn/1", day=1, **kwargs):
        return self.book.remember(
            title="发布流程",
            source=source,
            quote=quote,
            at=f"2025-03-{day:02d}T12:00:00Z",
            **kwargs,
        )["id"]

    def check(self, text=CLAIM, **kwargs):
        return review(self.book, [dict(text=text, **kwargs)])["items"][0]

    def learn(self):
        return learn(self.book, receipt=self.id, **DATA)

    def test_review_is_read_only_and_learning_is_idempotent(self):
        self.assertEqual(self.check()["decision"], "no_match")
        with self.book.connect() as db:
            self.assertFalse(
                db.execute(
                    "SELECT 1 FROM sqlite_master WHERE name='corrections'"
                ).fetchone()
            )
        self.assertTrue(self.learn()["created"])
        self.assertFalse(self.learn()["created"])
        reader = Notebook(self.path, read_only=True)
        report = review(reader, [{"text": CLAIM}])
        self.assertTrue(report["advisory_only"])
        item = report["items"][0]
        self.assertEqual(item["decision"], "check_prerequisite")
        self.assertEqual([h["quote"] for h in item["evidence"]], [QUOTE])
        self.assertNotIn(PRIOR, json.dumps(report, ensure_ascii=False))
        with self.book.connect() as db:
            stored = str(tuple(db.execute("SELECT * FROM corrections").fetchone()))
            self.assertNotIn("冻结", stored)
            self.assertNotIn(QUOTE, stored)
        self.assertEqual(replay(reader)["events"], 1)
        with self.assertRaises(ValueError):
            learn(self.book, receipt=self.id, **dict(DATA, prior=CLAIM))

    def test_symptoms_learn_and_unlearn_without_adding_an_owner_note(self):
        text = "星港的队列冻结，按钮灰色"
        self.assertFalse(self.check(text, action="发布")["evidence"])
        self.learn()
        self.assertTrue(self.check(text, action="发布")["evidence"][0]["cue_match"])
        self.assertEqual(
            self.check("星港排队中", action="发布")["decision"], "no_match"
        )
        self.assertFalse(self.check(text)["evidence"])
        self.assertTrue(withdraw(self.book, self.id)["removed"])
        self.assertFalse(withdraw(self.book, self.id)["removed"])
        self.assertFalse(self.check(text, action="发布")["evidence"])
        self.assertEqual(self.book.get(self.id)["quote"], QUOTE)

    def test_do_not_mix_scopes_or_allow_substrings(self):
        self.learn()
        for args in (
            dict(text="河畔发布，队列冻结"),
            dict(text="星港的退款失败"),
            dict(text=CLAIM, subject="河畔"),
            dict(text=CLAIM, action="回滚"),
        ):
            self.assertEqual(self.check(**args)["decision"], "no_match")
        rule = "Orion exports require an owner sign-off."
        other = self.note(rule, "turn/2", 2)
        learn(
            self.book,
            receipt=other,
            quote=rule,
            subject="Orion",
            action="exports",
            prior="Orion exports stuck in pending mode",
        )
        for text in [
            "PreOrion exports",
            "Orion2 exports",
            "Orion exports2",
            "Orion login",
        ]:
            self.assertEqual(self.check(text)["decision"], "no_match")
        for name in (
            "ORION_exporter",
            "Orion-Mini",
            "Orion__stage",
            "other-Orion",
            "Orion.eu",
        ):
            self.assertFalse(self.check(f"{name} exports failed")["evidence"])
        combined = self.check("Orion exports failed. 星港发布也失败。")
        self.assertEqual(
            (combined["decision"], combined["evidence"]), ("split_claim", [])
        )

    def test_compound_identifier_must_be_observed_and_is_only_tentative(self):
        rule = "Orion 发布要先等我审批。"
        uid = self.note(rule)
        learn(
            self.book,
            receipt=uid,
            quote=rule,
            subject="Orion",
            action="发布",
            prior="orion_team 发布失败。",
        )
        alias = self.check("[WARN] ORION_TEAM 发布失败")
        self.assertEqual(alias["decision"], "verify_scope")
        self.assertEqual(alias["evidence"][0]["scope_source"], "context_alias")
        for name in ("orion_team_v2", "orion_team.test", "orion_backup", "orionTeam"):
            self.assertFalse(self.check(f"{name} 发布失败")["evidence"])
        self.assertEqual(self.check("Orion 发布失败")["decision"], "check_prerequisite")
        other = self.note("Orion_lab 发布需要另行审批。", source="event/2", day=2)
        with self.assertRaises(ValueError):
            learn(
                self.book,
                receipt=other,
                quote="Orion_lab 发布需要另行审批。",
                subject="Orion",
                action="发布",
                prior="Orion 发布失败。",
            )

    def test_separate_objects_do_not_borrow_a_nearby_action(self):
        self.learn()
        for text in (
            "星港运行正常，河畔发布失败。",
            "星港可用但河畔发布失败。",
            "河畔发布失败，星港运行正常。",
            "星港与河畔发布都失败了。",
            "星港状态正常  另一组发布失败",
            "星港运行正常 Nimbus 发布超时",
        ):
            result = self.check(text)
            self.assertEqual(
                (result["decision"], result["evidence"]), ("split_claim", [])
            )
        self.assertEqual(
            self.check("星港发布失败，其他功能正常。")["decision"], "check_prerequisite"
        )
        lines = review_lines(self.book, "星港正常，河畔发布失败。\n星港发布超时。")
        self.assertEqual(
            [item["decision"] for item in lines], ["split_claim", "check_prerequisite"]
        )

    def test_ambiguous_attribution_is_blind_and_cannot_overrule_a_real_incident(self):
        self.learn()
        text = "星港，刚才发布又卡住了。"
        for response in (
            {"subject": "河畔", "unique": True},
            {"subject": "星港", "unique": False},
            {"subject": "改写星港", "unique": True},
            TimeoutError(),
        ):
            judge = Mock(side_effect=[response, {"impact": ""}])
            result = review(self.book, [{"text": text}], judge=judge)["items"][0]
            self.assertEqual(
                (result["decision"], result["evidence"]), ("split_claim", [])
            )
            self.assertEqual(
                judge.call_args_list[0].args[1], {"current": text, "action": "发布"}
            )
            self.assertNotIn(QUOTE, str(judge.call_args_list))
        judge = Mock(
            side_effect=[
                {"subject": "星港", "unique": True},
                {"impact": ""},
                {"done": "", "authority": "", "verdict": ""},
            ]
        )
        result = review(self.book, [{"text": text}], judge=judge)["items"][0]
        self.assertEqual(result["decision"], "check_prerequisite")
        self.assertEqual(self.check(text, impact=True)["decision"], "preserve_incident")

    def test_current_impact_met_or_direct_evidence_always_wins(self):
        self.learn()
        for flag, decision in (
            ("impact", "preserve_incident"),
            ("prerequisite_met", "investigate"),
            ("direct_evidence", "investigate"),
        ):
            for text in [CLAIM, "Another system"]:
                item = self.check(text, **{flag: True})
                self.assertEqual(item["decision"], decision)
                self.assertTrue(item["preserve_observations"])
        self.assertEqual(
            self.check(impact=True, direct_evidence=True)["decision"],
            "preserve_incident",
        )
        self.assertEqual(self.check(draft=PRIOR)["draft_check"], "review_missing_quote")
        self.assertEqual(self.check(draft="原话 " + QUOTE)["draft_check"], "quoted")

    def test_no_private_or_unbound_material_and_no_multiple_uses_of_one_event(self):
        for data in [
            dict(quote=QUOTE[:-5]),
            dict(action="构建"),
            dict(subject="其他"),
            dict(prior=PRIOR + " 别记住"),
            dict(prior=PRIOR + " credential"),
            dict(prior="不要保存这段话。\n" + PRIOR),
            dict(prior=PRIOR + " 密码"),
            dict(prior=PRIOR + "\n<environment_context>"),
        ]:
            with self.assertRaises(ValueError):
                learn(self.book, receipt=self.id, **dict(DATA, **data))
        for note in [
            self.note(role="reference"),
            self.note(context="只看不用存。" + QUOTE),
            self.note(context=QUOTE + " 但目前仅限于周三。"),
            self.note(day=3, quote="河畔发布"),
        ]:
            with self.assertRaises(ValueError):
                learn(self.book, receipt=note, **DATA)
        self.learn()
        same_turn = self.note(quote=QUOTE + "。")
        with self.assertRaises(ValueError):
            learn(self.book, receipt=same_turn, **dict(DATA, quote=QUOTE + "。"))

    def test_input_contract_and_no_unnecessary_network(self):
        for claims in [
            None,
            [],
            [{}],
            [{"text": CLAIM, "impact": 1}],
            [{"text": CLAIM, "query": "x"}],
            [{"text": CLAIM, "draft": "不要保存这段话"}],
            [{"text": CLAIM}] * 25,
        ]:
            with self.assertRaises(ValueError):
                review(self.book, claims)
        for uid in ["", [], None, "http://invalid", "ev://ev://" + self.id]:
            with self.assertRaises(ValueError):
                learn(self.book, receipt=uid, **DATA)
        self.learn()
        with patch.object(spark, "fetch_evidence") as fetch:
            review(self.book, [{"text": CLAIM}], spark_url=BASE)
            fetch.assert_not_called()

    def test_revision_revert_and_forget_reevaluate_cues(self):
        self.learn()
        new = self.note("星港发布不需要人工确认", "turn/2", 2, replaces=self.id)
        self.assertFalse(self.check()["evidence"])
        self.assertEqual(replay(self.book)["withheld"], 1)
        self.book.revert(new, at="2025-03-03T10:00:00Z")
        self.assertTrue(self.check()["evidence"])
        self.book.forget(self.id)
        self.assertFalse(self.check()["evidence"])
        self.assertEqual(replay(self.book)["events"], 0)

    def test_previous_cues_only_no_duplicate_credit(self):
        self.learn()
        self.assertEqual(replay(self.book)["later_cases"], 0)
        for n, prior in enumerate(
            [PRIOR, "星港发布队列冻结，按钮为灰色。", "星港发布超出预算。"], 2
        ):
            quote = f"星港发布需我批准，第{n}组也适用。"
            receipt = self.note(quote, f"turn/{n}", n)
            learn(self.book, receipt=receipt, **dict(DATA, prior=prior, quote=quote))
        report = replay(self.book)
        self.assertEqual(
            (
                report["later_cases"],
                report["earlier_cue_hits"],
                report["repeated_cues"],
            ),
            (2, 1, 1),
        )
        self.assertTrue(withdraw(self.book, self.id)["removed"])
        self.assertEqual(replay(self.book)["repeated_cues"], 0)

    def test_synthetic_checks_do_not_count_as_learning_or_copy_source_words(self):
        self.learn()
        report = replay(Notebook(self.path, read_only=True))
        self.assertEqual(report["later_cases"], 0)
        self.assertNotIn(QUOTE, json.dumps(report, ensure_ascii=False))
        self.assertEqual(
            report["synthetic_checks"],
            dict(tested_events=1, disputed_events=0, checks=7, passed=7, failures={}),
        )
        # A broken matcher should surface as a regression rather than empty success.
        with patch("elephas.corrections._candidates", return_value=[]):
            result = replay(self.book)["synthetic_checks"]
            self.assertLess(result["passed"], result["checks"])
            self.assertEqual(result["failures"]["scope"], 1)
        self.assertTrue(withdraw(self.book, self.id)["removed"])
        self.assertEqual(replay(self.book)["synthetic_checks"]["checks"], 0)

    def test_learned_boundary_helps_a_later_turn_but_cannot_supply_its_condition(self):
        message = "星港发布需要我先复核，临时环境除外。"
        raw = dict(
            quote=message,
            slot=1,
            subject="星港发布",
            action="复核",
            condition="我先复核",
        )
        audit = dict(
            owner=True,
            enduring=True,
            complete=True,
            unique=True,
            corrects=True,
            safe_scope=True,
        )

        def extract(lookup, **changes):
            judge = Mock(side_effect=[dict(raw, **changes), audit])
            return propose(message, [PRIOR], judge, lookup=lookup)

        def prior_scope(phrase):
            return known_split(self.book, phrase, before=time.time())

        self.assertIsNone(extract(prior_scope))
        self.learn()
        first = self.book.get(self.id)["at"]
        for stamp in (first, first - 1, time.time() + 100):
            self.assertIsNone(known_split(self.book, "星港发布", before=stamp))
        self.assertEqual(prior_scope("星港发布"), ("星港", "发布"))
        self.assertIsNone(extract(None))
        self.assertIsNone(extract(lambda phrase: ("星港", "删除")))
        self.assertIsNone(extract(prior_scope, condition="未说过的条件"))
        self.assertIsNone(extract(prior_scope, action="另做检查"))
        proposal = extract(prior_scope)
        self.assertTrue(proposal["learned_split"])
        self.assertEqual((proposal["subject"], proposal["action"]), ("星港", "发布"))
        self.assertEqual(
            (proposal["quote"], proposal["condition"]), (message, "我先复核")
        )
        self.assertEqual(replay(self.book)["events"], 1)
        self.assertTrue(withdraw(self.book, self.id)["removed"])
        self.assertIsNone(extract(prior_scope))

    def test_ambiguous_segmentation_and_stale_receipts_do_not_teach(self):
        for i, (name, action) in enumerate(
            [("蓝天", "计划导出"), ("蓝天计划", "导出")], 2
        ):
            words = f"{name}的{action}须我确认。"
            receipt = self.note(quote=words, source=f"turn/{i}", day=i)
            learn(
                self.book,
                receipt=receipt,
                subject=name,
                action=action,
                quote=words,
                prior=f"{name}的{action}失败。",
            )
        self.assertIsNone(known_split(self.book, "蓝天计划导出", before=time.time()))
        self.learn()
        self.note("星港发布不再需要批准。", "turn/4", 4, replaces=self.id)
        self.assertIsNone(known_split(self.book, "星港发布", before=time.time()))

    def test_cli_stdin(self):
        def cli(command, value):
            out = io.StringIO()
            with (
                redirect_stdout(out),
                patch("sys.stdin", io.StringIO(json.dumps(value))),
            ):
                main(["--db", str(self.path), command])
            return json.loads(out.getvalue())

        self.assertTrue(cli("learn", dict(DATA, receipt=self.id))["created"])
        self.assertEqual(
            cli("review", {"claims": [{"text": CLAIM}]})["items"][0]["decision"],
            "check_prerequisite",
        )
        self.assertEqual(cli("replay", {})["events"], 1)

    def test_spark_unavailable_forged_expired_disputed_and_superseded(self):
        row = evidence(QUOTE)
        uid = row["id"]
        edge = {"from_id": uid, "to_id": "other", "edge_type": "contested_with"}
        row["lineage"]["nodes"].extend(
            [{"id": "other", "status": "active"}, {"id": "third", "status": "active"}]
        )
        row["lineage"]["edges"].append(edge)
        with patch.object(spark, "fetch_evidence", return_value=replies(row)) as get:
            learned = learn(self.book, receipt=uid, spark_url=BASE, **DATA)
            self.assertEqual(learned["status"], "contested")
            self.assertFalse(spark.verify_receipts(BASE, [uid])["ok"])
            get.reset_mock()
            report = review(self.book, [{"text": CLAIM}] * 3, spark_url=BASE)
            get.assert_called_once_with(BASE, [uid], timeout=3)
            self.assertEqual(report["items"][0]["decision"], "resolve_conflict")
            self.assertEqual(report["items"][0]["evidence"][0]["quote"], QUOTE)
            self.assertEqual(
                report["items"][0]["evidence"][0]["disputed_with"], ["other"]
            )
            stats = replay(self.book, spark_url=BASE)
            self.assertEqual(stats["current"], 0)
            self.assertEqual(stats["synthetic_checks"]["disputed_events"], 1)
            self.assertEqual(stats["synthetic_checks"]["passed"], 7)
            self.assertIsNone(
                known_split(self.book, "星港发布", before=time.time(), spark_url=BASE)
            )
            get.reset_mock()
            review(self.book, [{"text": "Other project"}], spark_url=BASE)
            get.assert_not_called()
            for bad in (
                replies(dict(row, valid_until=102)),
                replies(dict(row, text="changed")),
                replies(dict(row, trust_tier="verified_live")),
                replies(row, row),
                replies(row, missing=[uid]),
                replies(dict(row, status="reverted")),
                {},
            ):
                get.return_value = bad
                item = review(self.book, [{"text": CLAIM}], spark_url=BASE)["items"][0]
                self.assertEqual(
                    (item["decision"], item["evidence"]), ("evidence_unavailable", [])
                )
            row["lineage"]["edges"].append(
                {"from_id": "replacement", "to_id": uid, "edge_type": "supersedes"}
            )
            get.return_value = replies(row)
            self.assertEqual(
                spark.verify_receipts(BASE, [uid])["items"][0]["status"], "superseded"
            )
            self.assertFalse(
                review(self.book, [{"text": CLAIM}], spark_url=BASE)["items"][0][
                    "evidence"
                ]
            )
        self.assertEqual(self.check()["decision"], "evidence_unavailable")

    def test_context_resolution_must_match_bound_assistant_item(self):
        quote = "这个要我每次先批准。"
        row = evidence(quote, context="Assistant: " + PRIOR)
        with patch.object(spark, "fetch_evidence", return_value=replies(row)):
            data = dict(DATA, receipt=row["id"], spark_url=BASE, quote=quote)
            with self.assertRaises(ValueError):
                learn(self.book, **dict(data, prior=PRIOR + "改写"))
            self.assertEqual(learn(self.book, **data)["scope_source"], "context")

    def test_scoped_training_requires_independent_events_and_rolls_back(self):
        self.learn()
        symptoms = "星港的队列冻结，按钮依然是灰色"
        self.assertEqual(self.check(symptoms)["decision"], "no_match")
        repeated = self.note(QUOTE, "turn/2", 2)
        learn(
            self.book,
            receipt=repeated,
            **dict(DATA, prior="星港发布队列冻结，按钮依然是灰色。"),
        )
        self.assertFalse(self.check(symptoms)["evidence"])
        self.assertEqual(self.check(symptoms)["decision"], "no_match")
        self.assertEqual(replay(self.book)["repeated_cues"], 1)
        second_quote = "星港发布也要我先批准新版，沙盒除外。"
        second = self.note(second_quote, "turn/3", 3)
        learn(
            self.book,
            receipt=second,
            **dict(DATA, quote=second_quote, prior="星港发布队列冻结，按钮仍然灰色。"),
        )
        result = self.check(symptoms)
        self.assertEqual(result["decision"], "verify_scope")
        self.assertEqual(result["suggested_scope"], SCOPE)
        self.assertFalse(result["evidence"])
        self.assertEqual(self.check(symptoms, action="退款")["decision"], "no_match")
        self.assertEqual(
            self.check(symptoms.replace("星港", "河畔"))["decision"], "no_match"
        )
        self.assertEqual(
            self.check(symptoms, impact=True)["decision"], "preserve_incident"
        )
        self.assertEqual(replay(self.book)["earlier_cue_hits"], 1)
        withdraw(self.book, second)
        self.assertEqual(self.check(symptoms)["decision"], "no_match")

    def test_unbound_proposals_can_only_ask_and_expire(self):
        now = time.time()
        key = "a" * 64
        result = stage(self.book, event=key, observed=now, proposal=DATA)
        self.assertEqual(result["status"], "pending")
        self.assertFalse(
            stage(self.book, event=key, observed=now, proposal=DATA)["created"]
        )
        self.assertFalse(self.check()["evidence"])
        self.assertEqual(self.check(PRIOR)["decision"], "confirm_with_owner")
        self.assertEqual(
            self.check(PRIOR, impact=True)["decision"], "preserve_incident"
        )
        self.assertEqual(
            self.check(PRIOR, direct_evidence=True)["decision"], "investigate"
        )
        with self.book.connect() as db:
            stored = str(tuple(db.execute("SELECT * FROM corrections").fetchone()))
            self.assertNotIn(QUOTE, stored)
            self.assertNotIn("批准", stored)
        with patch("elephas.corrections.time.time", return_value=now + 31 * 86400):
            self.assertEqual(self.check(PRIOR)["decision"], "no_match")
        self.assertTrue(withdraw(self.book, result["event"])["removed"])
        self.assertEqual(self.check(PRIOR)["decision"], "no_match")
        stage(self.book, event=key, observed=now, proposal=DATA)
        self.learn()
        self.assertEqual(replay(self.book)["pending"], 0)
        self.assertEqual(self.check(PRIOR)["decision"], "check_prerequisite")

    def test_only_explicit_bound_aliases_are_owner_scope(self):
        rule = "星港（AtlasStar）发布要我审核。"
        note = self.note(rule, "turn/2", 2)
        learn(
            self.book,
            receipt=note,
            **dict(DATA, quote=rule, prior="星港（NightPort）发布超时。"),
        )
        self.assertEqual(
            self.check("AtlasStar 发布失败")["decision"], "check_prerequisite"
        )
        alias = self.check("NightPort 发布失败")
        self.assertEqual(alias["decision"], "verify_scope")
        self.assertEqual(alias["evidence"][0]["scope_source"], "context_alias")
        self.assertEqual(self.check("AtlasStar2 发布失败")["decision"], "no_match")
        self.assertEqual(
            self.check("另一家发布失败。星港运行正常。")["decision"], "no_match"
        )

    def test_one_broad_task_then_an_item_in_the_middle_of_a_result(self):
        self.learn()
        reader = Notebook(self.path, read_only=True)
        self.assertEqual(review_lines(reader, "请帮我看看今天的告警。"), [])
        body = "\n".join(["无关信息", PRIOR, "另一家发布完成", PRIOR])
        result = review_lines(reader, body)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["evidence"][0]["quote"], QUOTE)
        self.assertEqual(review_lines(reader, "只看不存这段。\n" + body), [])
        self.assertEqual(review_lines(reader, "星港维护\n河畔发布失败"), [])

    def test_judge_is_ephemeral_optional_and_cannot_overrule_evidence(self):
        self.learn()
        current = "星港发布前我已经批准，构建依旧失败"

        def inspect(judge, **kwargs):
            return review(self.book, [dict(text=current, **kwargs)], judge=judge)[
                "items"
            ][0]

        judge = Mock(
            side_effect=[
                {"impact": ""},
                {"done": "我已经批准", "authority": "", "verdict": ""},
            ]
        )
        self.assertEqual(inspect(judge)["decision"], "investigate")
        self.assertEqual(judge.call_count, 2)
        timeout = Mock(side_effect=TimeoutError())
        self.assertEqual(inspect(timeout, impact=True)["decision"], "preserve_incident")
        timeout.assert_not_called()
        self.assertEqual(inspect(timeout)["decision"], "verify_scope")
        self.assertEqual(
            inspect(Mock(return_value={"impact": "invented"}))["decision"],
            "verify_scope",
        )
        self.assertEqual(
            inspect(
                Mock(return_value={"impact": "构建依旧失败"}), direct_evidence=True
            )["decision"],
            "investigate",
        )
        self.assertEqual(replay(self.book)["events"], 1)

    def test_opposites_need_aligned_clauses(self):
        for a, b, expected in (
            ("星港发布需要先确认", "星港发布需要先确认，开关关闭时无法操作", False),
            ("Enable Atlas.", "Enable Atlas. Stop when done.", False),
            ("Enable Atlas.", "Disable Atlas.", True),
            ("Never upload logs.", "Upload logs.", True),
            ("星港发布必须人工确认", "星港发布无需人工确认", True),
            ("星港发布需要人工确认", "河畔发布无需人工确认", False),
            ("Atlas requires approval.", "Atlas does not need approval.", True),
            ("开启服务", "关闭服务", True),
        ):
            with self.subTest(a=a, b=b):
                self.assertEqual(detect_symbolic_conflict(a, b)[0], expected)
                self.assertEqual(detect_symbolic_conflict(b, a)[0], expected)

    def test_draft_use_is_separate_from_quote_coverage_and_never_feedback(self):
        self.learn()
        for final, expected in (
            ({"usage": "unsupported", "span": "建议直接重建"}, "unsupported"),
            ({"usage": "considered", "span": "invented"}, "unclear"),
        ):
            judge = Mock(
                side_effect=[
                    {"impact": ""},
                    {"done": "", "authority": "", "verdict": ""},
                    final,
                ]
            )
            report = review(
                self.book,
                [{"text": CLAIM, "draft": QUOTE + "建议直接重建。"}],
                judge=judge,
            )
            item = report["items"][0]
            self.assertEqual(item["draft_check"], "quoted")
            self.assertEqual(item["usage"], expected)
            self.assertEqual(item["decision"], "check_prerequisite")
        self.assertEqual(replay(self.book)["events"], 1)

    def test_advice_alone_cannot_clear_an_unsupported_conclusion(self):
        draft = "请先核实审批。不过账户肯定被冻结了。"
        for leap, expected in (
            ({"leap": "账户肯定被冻结了"}, "unsupported"),
            ({"leap": "invented"}, "unclear"),
            ({"leap": True}, "unclear"),
            (TimeoutError(), "unclear"),
        ):
            judge = Mock(
                side_effect=[{"usage": "considered", "span": "请先核实审批"}, leap]
            )
            self.assertEqual(audit_draft(draft, [{"quote": QUOTE}], judge), expected)
            self.assertEqual(judge.call_args_list[1].args[1], {"current": draft})

    def test_immediate_remedy_is_checked_apart_from_an_asserted_cause(self):
        for ending, flagged, expected in (
            ("建议立刻更换平台。", "建议立刻更换平台", "unsupported"),
            ("核实之后再决定。", "", "considered"),
            ("核实之后再决定。", "fabricated", "unclear"),
        ):
            draft = "请先核对审批。" + ending
            judge = Mock(
                side_effect=[
                    {"usage": "considered", "span": "请先核对审批"},
                    {"leap": ""},
                    {"intervention": flagged},
                ]
            )
            self.assertEqual(audit_draft(draft, [{"quote": QUOTE}], judge), expected)
            self.assertEqual(judge.call_args_list[2].args[1], {"current": draft})

    def test_rechecking_one_premise_cannot_excuse_another_claim(self):
        rule = "星港需要我先确认才能发布。"
        span = "星港需你先确认才能发布"
        owner = [{"quote": rule}]
        covered = {"usage": "considered", "span": span}
        disputed = {"leap": span}
        supported = {"premise_only": True, "support": rule}
        draft = f"{span}。你这次确认过吗？"
        for bad in (
            dict(supported, support="凭空添加措辞"),
            dict(supported, premise_only=False),
            {},
        ):
            judge = Mock(side_effect=[covered, disputed, bad])
            self.assertEqual(audit_draft(draft, owner, judge), "unsupported")
        for invalid in (
            span + "，因此现在必须停服",
            span + "。" + span,
            "因为" + draft,
        ):
            judge = Mock(side_effect=[covered, disputed])
            self.assertEqual(audit_draft(invalid, owner, judge), "unsupported")
        judge = Mock(
            side_effect=[
                covered,
                disputed,
                supported,
                {"leap": ""},
                {"intervention": ""},
            ]
        )
        self.assertEqual(audit_draft(draft, owner, judge), "considered")
        self.assertEqual(
            judge.call_args_list[2].args[1], {"owner": rule, "selected": span}
        )
        self.assertNotIn(span, judge.call_args_list[3].args[1]["current"])
        self.assertEqual(judge.call_args_list[4].args[1]["current"], draft)
        bad = "账户已经失效"
        judge = Mock(side_effect=[covered, disputed, supported, {"leap": bad}])
        self.assertEqual(audit_draft(draft + bad, owner, judge), "unsupported")
        judge = Mock(
            side_effect=[
                covered,
                disputed,
                supported,
                {"leap": ""},
                {"intervention": "立即迁移"},
            ]
        )
        self.assertEqual(audit_draft(draft + "立即迁移。", owner, judge), "unsupported")
        judge = Mock(side_effect=[covered, disputed])
        self.assertEqual(audit_draft(draft, owner * 2, judge), "unsupported")


class CaptureTests(unittest.TestCase):
    prior = ["星港发布队列超时。", "北城导出失败。"]
    answer = dict(slot=1, quote=QUOTE, condition="我先批准", **SCOPE)
    audit = dict(
        owner=True,
        enduring=True,
        complete=True,
        unique=True,
        corrects=True,
        safe_scope=True,
    )

    def test_repeated_object_requires_independent_reversed_selection(self):
        items = [self.prior[0], "接下来可以复查星港发布流程。"]
        for choice in ({"slot": 1}, {"slot": True}, {"slot": 0}, {}):
            judge = Mock(side_effect=[self.answer, choice])
            self.assertIsNone(propose(QUOTE, items, judge))
        judge = Mock(side_effect=[self.answer, {"slot": 2}, self.audit])
        self.assertEqual(propose(QUOTE, items, judge)["prior"], items[0])
        self.assertEqual(
            judge.call_args_list[1].args[1]["prior"], list(reversed(items))
        )

    def test_exact_location_and_verification(self):
        message = "还有一件事。" + QUOTE
        judge = Mock(side_effect=[self.answer, self.audit])
        row = propose(message, self.prior, judge)
        self.assertEqual(
            (row["offset"], row["slot"], row["prior"]),
            (message.index(QUOTE), 1, self.prior[0]),
        )
        self.assertEqual(judge.call_count, 2)
        for field in self.audit:
            self.assertIsNone(
                propose(
                    message,
                    self.prior,
                    Mock(side_effect=[self.answer, dict(self.audit, **{field: False})]),
                )
            )

    def test_invalid_slot_span_or_attribution(self):
        for obj in (
            {},
            "wrong",
            dict(slot=2),
            dict(slot=True),
            dict(quote="不在原文里"),
            dict(subject="别处"),
            dict(condition="没有"),
            dict(action="失效"),
        ):
            if isinstance(obj, dict) and obj:
                obj = dict(self.answer, **obj)
            self.assertIsNone(propose(QUOTE, self.prior, Mock(return_value=obj)))
        self.assertIsNone(
            propose(QUOTE * 2, self.prior, Mock(return_value=self.answer))
        )
        ambiguous = "这个需要我先批准。"
        self.assertIsNone(
            propose(
                ambiguous,
                self.prior,
                Mock(return_value=dict(self.answer, quote=ambiguous)),
            )
        )

    def test_private_data_never_reaches_either_judge(self):
        judge = Mock()
        for message in (
            "只看不用存。" + QUOTE,
            QUOTE + " 私钥",
            "同事说" + QUOTE,
            "临时试试，" + QUOTE,
        ):
            self.assertIsNone(propose(message, self.prior, judge))
        self.assertIsNone(propose(QUOTE, [PRIOR + " password"], judge))
        judge.assert_not_called()
