"""Unit tests for the assistant agent. Run:  python -m unittest discover tests"""

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from assistant_agent import (Heard, MockASRChannel, RepairOutcomeModel, RuleExtractor,
                             SlotErrorEstimator, TextChannel, U2RAgent, make_policy,
                             score_dialogue, slot_features)
from assistant_agent.estimator import auroc
from assistant_agent.agent import Pending
from assistant_agent.policies import U2R
from assistant_agent.repair import decode_confirm, decode_spelled, is_cannot_type
from assistant_agent.scoring import classify_error
from assistant_agent.values import canonical, parse_time, values_match
from robot_customer import GoalBuilder, RobotCustomer, ScriptedBrain, run_dialogue, spell_out
from robot_customer.prompts import CANNOT_TYPE_LINE
from robot_customer.router import VALID_ACTIONS


class TestValues(unittest.TestCase):
    def test_time(self):
        for s, want in [("19:30", "19:30"), ("7:30 pm", "19:30"), ("seven thirty p m", "19:30"),
                        ("half past seven", "19:30"), ("noon", "12:00"), ("11:30", "11:30"),
                        ("seven oh five pm", "19:05"), ("1830", "18:30"), ("eight", "20:00")]:
            self.assertEqual(parse_time(s), want, s)

    def test_formats(self):
        self.assertEqual(canonical("phone", "four oh four, five five five, one two three four"), "404 555 1234")
        self.assertEqual(canonical("phone", "(404) 555-1234"), "404 555 1234")
        self.assertEqual(canonical("email", "varun dot k at gmail dot com"), "varun.k@gmail.com")
        self.assertEqual(canonical("people", "three"), "3")
        self.assertEqual(canonical("area", "the city center"), "centre")
        self.assertEqual(canonical("type", "a guest house"), "guesthouse")
        self.assertEqual(canonical("pricerange", "no preference"), "dontcare")
        self.assertTrue(values_match("name", "varun kamath", "Varun Kamath"))
        self.assertFalse(values_match("area", "nort", "north"))      # format only, never a fix

    def test_dontcare_phrasings(self):
        """No-preference answers the Qwen customer gave in smoke 7212405."""
        for s in ["I'm open to any kind of food.", "I'm open to any area.", "any kind of", "any area",
                  "any type", "any", "I'm not sure yet, any good spot will do.",
                  "I'm not particular about the area, just let me know what you recommend.",
                  "I don't have a specific price range in mind.", "no preference", "up to you",
                  "Just suggest something based on the area."]:
            self.assertEqual(canonical("area", s), "dontcare", s)
        for s, slot in [("centre", "area"), ("anna kowalski", "name"), ("moderate", "pricerange"),
                        ("international", "food"), ("north american", "food"), ("tuesday", "day"),
                        ("Danny Boone", "name"), ("company", "name")]:
            self.assertNotEqual(canonical(slot, s), "dontcare", s)

    def test_error_types(self):
        self.assertEqual(classify_error("name", "Varun Kamath", "varun kamath"), "correct")
        self.assertEqual(classify_error("name", "Varun Kamath", "varun"), "deletion")
        self.assertEqual(classify_error("name", "Varun Kamath", "varun ka math"), "substitution")
        self.assertEqual(classify_error("email", "vk@gmail.com", "vk@gmail.comm"), "insertion")


class TestRepairDecoding(unittest.TestCase):
    def test_spell_round_trip(self):
        """Whatever the robot customer spells, the agent must decode back exactly."""
        b = GoalBuilder()
        for seed in range(300):
            g = b.build(seed)
            for slot, v in g.slots.items():
                got = decode_spelled(spell_out(v, slot), slot)
                self.assertTrue(values_match(slot, got, v), f"{slot}: {v!r} -> {spell_out(v, slot)!r} -> {got!r}")

    def test_spell_odd_names_and_whisper_styles(self):
        for v in ["Sean O'Connor", "Anna Smith-Jones", "Li Na"]:
            self.assertTrue(values_match("name", decode_spelled(spell_out(v, "name"), "name"), v), v)
        self.assertEqual(decode_spelled("V-A-R-U-N, K-A-M-A-T-H", "name"), "varun kamath")
        self.assertEqual(decode_spelled("v a r u n dot k at gmail dot com", "email"), "varun.k@gmail.com")
        self.assertEqual(decode_spelled("varun.k@gmail.com", "email"), "varun.k@gmail.com")
        self.assertEqual(decode_spelled("4 0 4, 5 5 5, 1 2 3 4", "phone"), "404 555 1234")
        # Smoke 7223241: Whisper hyphenated a symbol word into the letter chain.
        self.assertEqual(decode_spelled("D-E-N-N-I-S dot B-AT-O-U-T-L-O-O-K dot com", "email"),
                         "dennis.b@outlook.com")
        # 'at' misheard as 'F': still wrong (truth is varun.k@gmail.com), but values.restore_at
        # puts an '@' in front of the common domain instead of leaving it out
        self.assertEqual(decode_spelled("V-A-R-U-N dot K-F-G-M-A-I-L dot com", "email"), "varun.kf@gmail.com")
        self.assertEqual(decode_spelled("M. A. R. Y. dash. J. A. N. E.", "name"), "mary-jane")

    def test_typed_closed_list_values_are_snapped(self):
        from assistant_agent.repair import decode_typed, edit_distance
        self.assertEqual(edit_distance("satruday", "saturday"), 1)          # a swap is one edit
        # midterm typed values that were committed wrong
        for slot, typed, want in [("day", "satruday", "saturday"), ("day", "sundya", "sunday"),
                                  ("pricerange", "expensiev", "expensive"), ("area", "Souht", "south"),
                                  ("type", "guesthosue", "guesthouse"), ("food", "itlaian", "italian")]:
            self.assertEqual(decode_typed(typed, slot), want, typed)
        self.assertEqual(decode_typed("wast", "area"), "wast")             # east or west: don't guess
        self.assertEqual(decode_typed("xyzzy", "food"), "xyzzy")           # nothing close: keep it
        self.assertEqual(decode_typed("Jlel Garcia", "name"), "jlel garcia")  # open slots are untouched

    def test_short_dontcare_values(self):
        # midterm extractor outputs that were scored as spurious slots
        for slot, v in [("area", "anywhere"), ("food", "any kind is fine"), ("area", "Any area."),
                        ("pricerange", "any price range works"), ("type", "either one is fine"),
                        ("food", "any type of food")]:
            self.assertEqual(canonical(slot, v), "dontcare", v)
        # a real value that merely contains such a word is kept
        for slot, v in [("area", "anywhere in the centre"), ("food", "anything italian"),
                        ("name", "Anya Smith"), ("type", "guesthouse")]:
            self.assertNotEqual(canonical(slot, v), "dontcare", v)

    def test_spell_email_keeps_literal_dots(self):
        # real Whisper outputs from experiment_logs/midterm_7210236 that lost their dots
        self.assertEqual(decode_spelled("stephanie.g at gmail.com", "email"), "stephanie.g@gmail.com")
        self.assertEqual(decode_spelled("MEGANCHANG5, 0 at gmail.com.", "email"), "meganchang50@gmail.com")
        self.assertEqual(decode_spelled("D-E-N-N-I-S dot B-AT-O-U-T-L-O-O-K dot com", "email"),
                         "dennis.b@outlook.com")
        # '@' glued away before a common domain (also midterm Whisper outputs)
        self.assertEqual(decode_spelled("charmonatgmail.com", "email"), "charmon@gmail.com")
        self.assertEqual(decode_spelled("areedat, outlook.com", "email"), "areed@outlook.com")
        self.assertEqual(decode_spelled("sara.f-gmail.com", "email"), "sara.f@gmail.com")
        self.assertEqual(canonical("email", "aromanatoutlook.com"), "aroman@outlook.com")
        # 'at' that belongs to the name stays: 'pat at gmail' -> 'patatgmail' -> pat@
        self.assertEqual(canonical("email", "patatgmail.com"), "pat@gmail.com")
        # unknown domain: leave it alone rather than guess
        self.assertEqual(canonical("email", "areedat.com"), "areedat.com")
        # dots between single letters are still pauses
        self.assertEqual(decode_spelled("V.A.R.U.N. dot K. at G.M.A.I.L. dot com.", "email"), "varun.k@gmail.com")

    def test_confirm(self):
        r = RuleExtractor()
        self.assertEqual(decode_confirm("Yes, that's right.", "day", "friday", r), ("yes", "friday"))
        self.assertEqual(decode_confirm("No, it's Saturday.", "day", "friday", r), ("no", "saturday"))
        self.assertEqual(decode_confirm("No, it's 404 555 1234.", "phone", "404 555 1233", r),
                         ("no", "404 555 1234"))
        self.assertEqual(decode_confirm("No, that's wrong.", "name", "varun", r), ("no", None))

    def test_cannot_type(self):
        self.assertTrue(is_cannot_type(CANNOT_TYPE_LINE))
        self.assertFalse(is_cannot_type("A guesthouse, please."))


class TestRuleExtractor(unittest.TestCase):
    def test_openers_and_answers(self):
        r = RuleExtractor()
        self.assertEqual(r.extract("Hi, I'm looking for a guesthouse in the north."),
                         ("hotel", {"area": "north", "type": "guesthouse"}))
        dom, v = r.extract("Hi, I'd like to book a table at a thai place in the centre.")
        self.assertEqual((dom, v), ("restaurant", {"area": "centre", "food": "thai"}))
        self.assertEqual(r.extract("It's Varun Kamath.", asked_slot="name")[1], {"name": "Varun Kamath"})
        self.assertEqual(r.extract("For 3 people.", asked_slot="people")[1], {"people": "3"})
        self.assertEqual(r.extract("At 19:30.", asked_slot="time")[1], {"time": "19:30"})
        self.assertEqual(r.extract("My number is 404 555 1234.", asked_slot="phone")[1],
                         {"phone": "404 555 1234"})
        self.assertEqual(r.extract("I don't have a preference.", asked_slot="area")[1], {"area": "dontcare"})

    def test_whisper_formats_seen_on_pace(self):
        # Transcripts Whisper small.en produced in the PACE smoke test (job 7209938).
        r = RuleExtractor()
        for heard, want in [("My email is varun.k at gmail.com.", "varun.k@gmail.com"),
                            ("My email is meganchang50 at gmail.com.", "meganchang50@gmail.com"),
                            ("My email is meganchang50@gmail.com.", "meganchang50@gmail.com")]:
            self.assertEqual(r.extract(heard, asked_slot="email")[1], {"email": want}, heard)
        for heard in ("VARUNKAMATH", "VARUN KAM-ATH", "VARUN KAMATH"):
            self.assertTrue(values_match("name", decode_spelled(heard, "name"), "Varun Kamath"), heard)
        self.assertFalse(values_match("name", "Var Cameth", "Varun Kamath"))
        # 'k at' heard as 'kiat': restore_at gives varun.ki@gmail.com, still (correctly) scored wrong
        self.assertEqual(decode_spelled("varun.kiatgmail.com", "email"), "varun.ki@gmail.com")
        self.assertFalse(values_match("email", decode_spelled("varun.kiatgmail.com", "email"), "varun.k@gmail.com"))


class TestLLMExtractor(unittest.TestCase):
    class FakeLLM:
        def __init__(self, reply):
            self.reply, self.seen = reply, None

        def chat(self, messages, max_tokens=200):
            self.seen = messages
            return self.reply

    def test_parses_and_filters(self):
        from assistant_agent import LLMExtractor
        llm = self.FakeLLM('Sure! ```json\n{"domain": "Hotel", "slots": {"area": "nort", '
                           '"stars": "4", "people": null}}\n```')
        dom, vals = LLMExtractor(llm).extract("a place in the nort", asked_slot="area")
        self.assertEqual((dom, vals), ("hotel", {"area": "nort"}))     # kept as heard; unknown slot dropped
        self.assertIn("The assistant just asked about: area", llm.seen[0]["content"])

    def test_falls_back_to_rules_on_garbage(self):
        from assistant_agent import LLMExtractor
        dom, vals = LLMExtractor(self.FakeLLM("I think north")).extract("In the north, please.", "area")
        self.assertEqual(vals, {"area": "north"})

    def test_whisper_gets_spell_prompt_only_on_spelling_turns(self):
        from types import SimpleNamespace
        from assistant_agent.audio import SPELL_PROMPT, AudioChannel

        class FakeASR:
            prompts = []

            def recognize(self, audio, seed=0, prompt=None):
                self.prompts.append(prompt)
                return {"text": "x", "words": [], "samples": [], "no_speech_prob": 0.0,
                        "compression_ratio": 1.0, "avg_logprob": 0.0}

        tts = SimpleNamespace(cache={"a.wav": [0.0] * 1600})
        mixer = SimpleNamespace(mix=lambda s, c, snr, rng: (s, None), blind_snr=lambda m: 40.0)
        asr = FakeASR()
        ch = AudioChannel(tts, asr, mixer)
        for action in ("spell", "normal", "confirm"):
            ch(SimpleNamespace(mode="speech", audio_file="a.wav", turn=1, assistant_action=action))
        self.assertEqual(asr.prompts, [SPELL_PROMPT, None, None])
        AudioChannel(tts, asr, mixer, spell_prompt=None)(
            SimpleNamespace(mode="speech", audio_file="a.wav", turn=1, assistant_action="spell"))
        self.assertIsNone(asr.prompts[-1])                                # switch it off

    def test_clean_check_7433107_fixes(self):
        """Run 7433107: Whisper drops one of two spelled 'O's ('Y. A. H. O.'), trailing
        pleasantries and hyphens got glued in, 'for' inside a phone number, 'single'/'night'."""
        from assistant_agent.repair import decode_spelled
        self.assertEqual(decode_spelled("T. S. A. N. D. O. V. A. L. at. Y. A. H. O. dot. com.", "email"),
                         "tsandoval@yahoo.com")
        self.assertEqual(decode_spelled("A. R. O. M. A. N. at. O. U. T. L. O. K. dot. com.", "email"),
                         "aroman@outlook.com")
        self.assertEqual(canonical("email", "x@acme.com"), "x@acme.com")         # not a common domain
        self.assertEqual(canonical("email", "x@gmial.com"), "x@gmail.com")       # a swap is one edit
        self.assertEqual(decode_spelled("T. A. M. M. Y. space, S. M. I. T. H. Thank you very much.", "name"),
                         "tammy smith")
        self.assertEqual(decode_spelled("Y. O. U. N. G", "name"), "young")       # a lone 'you' is kept
        self.assertEqual(decode_spelled("C-H-A-R-M-O-N- at. G-M-A-I-L dot com.", "email"), "charmon@gmail.com")
        self.assertEqual(canonical("phone", "600 for 976113"), "600 497 6113")
        self.assertEqual(canonical("phone", "404 555 1234"), "404 555 1234")
        self.assertEqual(canonical("people", "single"), "1")
        self.assertEqual(canonical("stay", "night"), "1")
        self.assertEqual(canonical("stay", "3 nights"), "3")

    def test_fit_7435332_fixes(self):
        """Fit run: Whisper's '5.30 p.m.' reached canonical as '5 30 p m' and stayed unparsed;
        the goal time '10:15' was read as 22:15; 'gastropub style'; stay='weekend trip'."""
        for s, want in [("5 30 p m", "17:30"), ("10 15 a m", "10:15"), ("1230 p m", "12:30"),
                        ("10:15", "10:15"), ("7:30", "19:30"), ("ten fifteen", "10:15")]:
            self.assertEqual(canonical("time", s), want, s)
        self.assertEqual(canonical("food", "gastropub style"), "gastropub")
        from assistant_agent import LLMExtractor
        ex = LLMExtractor(self.FakeLLM('{"domain": "hotel", "slots": {"stay": "weekend trip", "day": "friday"}}'))
        self.assertEqual(ex.extract("A weekend trip from Friday.", asked_slot="day")[1], {"day": "friday"})

    def test_for_people_homophone(self):
        """Smoke 7431532: "Four people." -> Whisper "For people." -> LLM people='people'."""
        from assistant_agent import LLMExtractor
        from assistant_agent.values import fix_count_homophones
        ex = LLMExtractor(self.FakeLLM('{"domain": null, "slots": {"people": "people"}}'))
        self.assertEqual(ex.extract("For people.", asked_slot="people")[1], {"people": "four"})
        self.assertEqual(ex.filled_from_rules, "people")
        r = RuleExtractor()
        self.assertEqual(canonical("stay", r.extract("To nights, please.", asked_slot="stay")[1]["stay"]), "2")
        self.assertEqual(canonical("people", r.extract("A table for 6 people.", asked_slot="people")[1]["people"]), "6")
        # only right before a count noun
        self.assertEqual(fix_count_homophones("a table for two"), "a table for two")
        self.assertEqual(fix_count_homophones("i'd like to book"), "i'd like to book")
        # a real number from the LLM is kept
        ok = LLMExtractor(self.FakeLLM('{"domain": null, "slots": {"people": "4"}}'))
        self.assertEqual(ok.extract("For people.", asked_slot="people")[1], {"people": "4"})

    def test_truncated_spoken_email_is_rebuilt(self):
        """Smoke 7222740: Whisper 'Meghan Chang 5-0 at gmail.com' -> LLM kept only '5-0@gmail.com'."""
        from assistant_agent import LLMExtractor
        ex = LLMExtractor(self.FakeLLM('{"domain": null, "slots": {"email": "5-0 at gmail.com"}}'))
        _, vals = ex.extract("It's Meghan Chang 5-0 at gmail.com.", asked_slot="email")
        self.assertEqual(canonical("email", vals["email"]), "meghanchang50@gmail.com")
        ex = LLMExtractor(self.FakeLLM('{"domain": null, "slots": {"email": "dennis.b@outlook.com"}}'))
        _, vals = ex.extract("dennis.b@outlook.com.", asked_slot="email")
        self.assertEqual(vals["email"], "dennis.b@outlook.com")             # already whole: LLM kept
        self.assertIsNone(ex.filled_from_rules)

    def test_asked_slot_missing_from_valid_json_comes_from_rules(self):
        """Smoke 7212405: a bare '377 963 1537.' came back as valid JSON with no phone."""
        from assistant_agent import LLMExtractor
        ex = LLMExtractor(self.FakeLLM('{"domain": null, "slots": {}}'))
        self.assertEqual(ex.extract("377 963 1537.", asked_slot="phone")[1], {"phone": "377 963 1537"})
        self.assertEqual(ex.filled_from_rules, "phone")
        dom, vals = ex.extract("I'm open to any kind of food.", asked_slot="food")
        self.assertEqual(canonical("food", vals["food"]), "dontcare")
        ex = LLMExtractor(self.FakeLLM('{"domain": null, "slots": {"phone": "377 963 1537"}}'))
        ex.extract("377 963 1537.", asked_slot="phone")
        self.assertIsNone(ex.filled_from_rules)                        # LLM had it: rules not used


class TestPolicies(unittest.TestCase):
    TABLE = {"confirm|*": {"r": 0.5, "e": 0.02, "n_wrong": 100, "n_right": 100},
             "spell|*": {"r": 0.8, "e": 0.05, "n_wrong": 100, "n_right": 100},
             "type|*": {"r": 0.95, "e": 0.01, "n_wrong": 100, "n_right": 100}}

    def test_u2r_choices(self):
        u = U2R(RepairOutcomeModel(self.TABLE))
        for p, want in [(0.05, "accept"), (0.3, "confirm"), (0.9, "type")]:
            self.assertEqual(u.choose({"p_hat": p, "slot_type": "name"}), want)
        self.assertNotEqual(u.choose({"p_hat": 0.9, "slot_type": "name", "can_type": False}), "type")

    def test_p_star_is_the_crossing(self):
        u = U2R(RepairOutcomeModel(self.TABLE), C_w=20.0)    # with C_w = 60 s TYPE beats SPELL everywhere
        p = u.p_star("name")
        self.assertIsNotNone(p)
        self.assertIsNone(U2R(RepairOutcomeModel(self.TABLE)).p_star("name"))
        c = u.expected_costs(p, "name")
        self.assertAlmostEqual(c["spell"], c["type"], places=9)

    def test_outcome_smoothing_and_pooling(self):
        rows = ([{"policy": "spell", "mode": "speech", "slot_type": "name", "true_value": "x",
                  "committed_value": "x", "first_correct": False, "committed_correct": True}] * 3 +
                [{"policy": "spell", "mode": "speech", "slot_type": "name", "true_value": "x",
                  "committed_value": "x", "first_correct": True, "committed_correct": True}] * 5)
        m = RepairOutcomeModel(min_n=20).fit(rows)
        self.assertAlmostEqual(m.table["spell|*"]["r"], 4 / 5)         # (3+1)/(3+2)
        self.assertAlmostEqual(m.table["spell|*"]["e"], 1 / 7)         # (0+1)/(5+2)
        self.assertEqual(m.get("spell", "name"), m.get("spell", "email"))  # small cell -> pooled
        self.assertEqual(m.get("accept", "name"), (0.0, 0.0))

    def test_all_specs_build(self):
        o = RepairOutcomeModel(self.TABLE)
        for spec in ["accept", "confirm", "spell", "type", "typed", "threshold:-0.5", "llm",
                     "threshold-confirm:-0.5", "threshold-confirm", "phat-confirm:0.3", "phat-confirm",
                     "u2r", "u2r:5", "u2r-notype"]:
            make_policy(spec, o)

    def test_confirm_baselines(self):
        tc, pc = make_policy("threshold-confirm:-0.5"), make_policy("phat-confirm:0.3")
        self.assertEqual(tc.choose({"features": {"mean_logprob": -0.9}}), "confirm")
        self.assertEqual(tc.choose({"features": {"mean_logprob": -0.1}}), "accept")
        self.assertEqual(make_policy("threshold:-0.5").choose({"features": {"mean_logprob": -0.9}}), "type")
        self.assertEqual((pc.choose({"p_hat": 0.5}), pc.choose({"p_hat": 0.1})), ("confirm", "accept"))
        from assistant_agent.export import policy_name
        self.assertEqual([policy_name(s) for s in ("threshold:-0.5", "threshold-confirm:-0.5", "phat-confirm:0.3")],
                         ["raw_conf_threshold", "raw_conf_confirm", "phat_confirm0.3"])


class TestEstimator(unittest.TestCase):
    def _data(self, n, rng):
        rows, y = [], []
        for _ in range(n):
            wrong = rng.random() < 0.2
            rows.append({"min_logprob": rng.gauss(-2.0 if wrong else -0.3, 0.6),
                         "mean_logprob": rng.gauss(-1.0 if wrong else -0.1, 0.3),
                         "agreement": rng.uniform(0, 0.6) if wrong else rng.uniform(0.5, 1),
                         "no_speech_prob": rng.uniform(0, 0.1), "compression_ratio": rng.uniform(1, 1.5),
                         "snr_est": rng.gauss(10, 5), "slot_type": rng.choice(["name", "category"])})
            y.append(int(wrong))
        return rows, y

    def test_learns_calibrates_and_saves(self):
        rng = random.Random(0)
        tr, ytr = self._data(800, rng)
        cal, ycal = self._data(300, rng)
        te, yte = self._data(300, rng)
        est = SlotErrorEstimator().fit(tr, ytr).calibrate(cal, ycal, "temperature")
        self.assertGreater(auroc(yte, est.predict(te)), 0.9)
        self.assertGreater(est.coefficients()["agreement"], -100)
        with tempfile.TemporaryDirectory() as d:
            est.save(Path(d) / "e.json")
            est2 = SlotErrorEstimator.load(Path(d) / "e.json")
        np.testing.assert_allclose(est.predict(te), est2.predict(te))
        p0 = est.predict_one(None, "name")                   # no features -> slot-type prior
        self.assertTrue(0 < p0 < 1)
        est.calibrate(cal, ycal, "platt")
        self.assertGreater(auroc(yte, est.predict(te)), 0.9)

    def test_auroc_matches_pair_count(self):
        rng = np.random.default_rng(1)
        y, p = rng.integers(0, 2, 60), rng.integers(0, 5, 60) / 4
        pos, neg = p[y == 1], p[y == 0]
        brute = np.mean([(a > b) + 0.5 * (a == b) for a in pos for b in neg])
        self.assertAlmostEqual(auroc(y, p), brute)


def _run(seed, spec, channel=None, outcomes=None, estimator=None, cannot_type_rate=0.2):
    goal = GoalBuilder(cannot_type_rate=cannot_type_rate).build(seed)
    customer = RobotCustomer(goal, ScriptedBrain())
    agent = U2RAgent(make_policy(spec, outcomes), RuleExtractor(), estimator)
    channel = channel or TextChannel()
    run_dialogue(customer, lambda pkg: agent.step(channel(pkg) if pkg else None), max_turns=40)
    return customer, agent


class TestAgentDialogues(unittest.TestCase):
    def test_labels_are_valid_for_the_router(self):
        for spec in ["accept", "confirm", "spell", "type", "typed"]:
            customer, _ = _run(3, spec)
            for h in customer.history:
                if h["speaker"] == "assistant":
                    self.assertIn(h["action"], VALID_ACTIONS)

    def test_perfect_channel_fills_every_slot(self):
        for spec in ["accept", "confirm", "spell"]:
            for seed in range(25):
                customer, agent = _run(seed, spec)
                rows, dlg = score_dialogue(agent, customer, {"policy": spec})
                self.assertTrue(dlg["task_success"], (spec, seed, dlg["wrong_slots"], agent.final_state()))
                self.assertEqual(dlg["n_missed"] + dlg["n_spurious"], 0)

    def test_cannot_type_falls_back_to_spelling_once(self):
        seed = next(s for s in range(100) if not GoalBuilder().build(s).can_type)
        customer, agent = _run(seed, "type")
        paths = [p.path for p in customer.packages]
        self.assertEqual(paths.count("cannot_type"), 1)              # TYPE is never asked again
        self.assertIn("spell", paths)
        self.assertTrue(any(a["repair_channel"].startswith("spell_fallback") for a in agent.attempts))
        rows, dlg = score_dialogue(agent, customer, {"policy": "type"})
        self.assertTrue(dlg["joint_goal_correct"])                   # spelling has no typos

    def test_typed_value_read_back_and_retyped_on_no(self):
        """A typo is caught by the read-back; the retype fixes it (typo_review=0, high rate)."""
        seed = next(s for s in range(100) if GoalBuilder().build(s).can_type)
        goal = GoalBuilder().build(seed)
        customer = RobotCustomer(goal, ScriptedBrain(), typo_rate=0.15)
        agent = U2RAgent(make_policy("type"), RuleExtractor())
        ch = TextChannel()
        run_dialogue(customer, lambda pkg: agent.step(ch(pkg) if pkg else None), max_turns=60)
        typed = [a for a in agent.attempts if a["action"] == "type" and "typed_value" in a]
        self.assertTrue(typed)
        self.assertTrue(all(a["repair_channel"].endswith("+readback") for a in typed))
        retyped = [a for a in typed if a["retypes"]]
        self.assertTrue(retyped, "expected at least one typo caught at a 15% rate")
        for a in typed:                                # no retype -> the read-back said yes
            if not a["retypes"]:
                self.assertTrue(values_match(a["slot"], a["committed_value"], goal.slots[a["slot"]]))
        no_rb = U2RAgent(make_policy("type"), RuleExtractor(), type_readback=False)
        run_dialogue(RobotCustomer(goal, ScriptedBrain(), typo_rate=0.15),
                     lambda pkg: no_rb.step(ch(pkg) if pkg else None), max_turns=60)
        self.assertFalse(any("typed_value" in a for a in no_rb.attempts))

    def _drive_texts(self, agent, slot, texts):
        """Feed customer replies to an agent that just asked for ``slot``."""
        agent.domain = "restaurant"
        agent.turns = [{"text": "hi"}]
        agent.pending = Pending(slot, "normal", None)
        outs = []
        for i, t in enumerate(texts, start=1):
            outs.append(agent.step(Heard(t, turn=i)))
        return outs

    def test_spoken_correction_is_rechecked(self):
        """Smoke 7222740: 'No, it's meganchang50...' was heard as megancheng50 and committed."""
        agent = U2RAgent(make_policy("confirm"), RuleExtractor())
        outs = self._drive_texts(agent, "email", ["It's meghanchang50 at gmail.com.",
                                                  "No, it's megancheng50 at gmail.com.",
                                                  "No, that's wrong."])
        self.assertEqual(outs[1]["action"], "confirm")
        self.assertIn("megancheng50@gmail.com", outs[1]["text"])          # the correction is read back
        self.assertEqual(outs[2]["action"], "spell")                      # second "no" -> spell
        att = agent.attempts[0]
        self.assertIsNone(att["committed_value"])
        self.assertEqual(att["repair_channel"], "confirm+recheck+spell")
        out = agent.step(Heard("M. E. G. A. N. C. H. A. N. G. 5. 0. at. G. M. A. I. L. dot. com.", turn=4))
        self.assertEqual(out["action"], "confirm")                        # the spelling is read back
        self.assertIn("meganchang50@gmail.com", out["text"])
        agent.step(Heard("Yes, that's right.", turn=5))
        self.assertEqual(att["committed_value"], "meganchang50@gmail.com")

        agent = U2RAgent(make_policy("confirm"), RuleExtractor())        # correction confirmed
        self._drive_texts(agent, "email", ["It's meghanchang50 at gmail.com.",
                                           "No, it's meganchang50 at gmail.com.", "Yes, that's right."])
        self.assertEqual(agent.attempts[0]["committed_value"], "meganchang50@gmail.com")

        agent = U2RAgent(make_policy("confirm"), RuleExtractor())        # non-entity: taken directly
        self._drive_texts(agent, "day", ["On tuesday.", "No, it's thursday."])
        self.assertEqual(agent.attempts[0]["committed_value"], "thursday")

    def test_spelled_value_is_read_back(self):
        """Fit replays: spelling broke 14-21% of right names/emails ('D-E-N-N-I-S' -> 'dnnis').
        The spelled value is read back; on "no" the agent switches to typing."""
        agent = U2RAgent(make_policy("spell"), RuleExtractor())
        outs = self._drive_texts(agent, "name", ["It's Dennis Boone.", "D. N. N. I. S. space B. O. O. N. E.",
                                                 "No, that's not right."])
        att = agent.attempts[0]
        self.assertEqual(outs[1]["action"], "confirm")
        self.assertIn("Dnnis Boone", outs[1]["text"])
        self.assertEqual(outs[2]["action"], "type")                       # letters by voice failed
        self.assertIsNone(att["committed_value"])
        out = agent.step(Heard("Dennis Boone", mode="typed", turn=4))
        self.assertEqual(out["action"], "confirm")                        # typed read-back
        agent.step(Heard("Yes, that's right.", turn=5))
        self.assertEqual(att["committed_value"], "dennis boone")
        self.assertEqual(att["repair_channel"], "spell+readback+type+readback")

        agent = U2RAgent(make_policy("spell"), RuleExtractor())          # cannot type: spell once more
        agent.user_cannot_type = True
        self._drive_texts(agent, "name", ["It's Dennis Boone.", "D. N. N. I. S. space B. O. O. N. E.",
                                          "No.", "D. E. N. N. I. S. space B. O. O. N. E."])
        att = agent.attempts[0]
        self.assertEqual(att["committed_value"], "dennis boone")
        self.assertEqual(att["repair_channel"], "spell+readback+respell")

        agent = U2RAgent(make_policy("spell"), RuleExtractor(), spell_readback=False)   # ablation
        self._drive_texts(agent, "name", ["It's Dennis Boone.", "D. N. N. I. S. space B. O. O. N. E."])
        self.assertEqual(agent.attempts[0]["committed_value"], "dnnis boone")

    def test_only_name_and_email_are_spelled(self):
        for seed in range(10):
            customer, agent = _run(seed, "spell")
            spelled = {p.slot for p in customer.packages if p.path == "spell"}
            self.assertLessEqual(spelled, {"name", "email"}, seed)
            for a in agent.attempts:
                if a["mode"] == "speech" and a["slot"] not in ("name", "email"):
                    self.assertEqual((a["chosen_action"], a["action"], a["repair_channel"]),
                                     ("spell", "confirm", "spell->confirm"))

    def test_resolve_and_allowed_actions(self):
        from assistant_agent.config import allowed_actions, resolve_action
        self.assertEqual(allowed_actions("email"), ("accept", "confirm", "spell", "type"))
        self.assertEqual(allowed_actions("area"), ("accept", "confirm", "type"))
        self.assertEqual(allowed_actions("area", can_type=False), ("accept", "confirm"))
        self.assertEqual(resolve_action("name", "type", can_type=False), ("spell", "spell_fallback"))
        self.assertEqual(resolve_action("time", "type", can_type=False), ("confirm", "confirm_fallback"))
        self.assertEqual(resolve_action("food", "spell"), ("confirm", "spell->confirm"))
        self.assertEqual(resolve_action("food", "type"), ("type", "type"))

    def test_u2r_never_spells_a_category(self):
        # outcome table where SPELL looks best everywhere: U2R must still not pick it for 'area'
        table = {k: dict(v) for k, v in TestPolicies.TABLE.items()}
        for k in table:
            if k.startswith("spell|"):
                table[k].update(r=0.99, e=0.0, c=0.1)
        u = U2R(RepairOutcomeModel(table))
        from assistant_agent.config import allowed_actions
        ctx = {"p_hat": 0.9, "slot_type": "category", "actions": allowed_actions("area")}
        self.assertNotEqual(u.choose(ctx), "spell")
        ctx = {"p_hat": 0.9, "slot_type": "name", "actions": allowed_actions("name")}
        self.assertEqual(u.choose(ctx), "spell")

    def test_typed_baseline_asks_by_typing(self):
        seed = next(s for s in range(100) if GoalBuilder().build(s).can_type)
        customer, agent = _run(seed, "typed")
        asks = [h for h in customer.history if h["speaker"] == "assistant" and h["slot"]]
        questions = [h for h in asks if not h["text"].startswith("Thanks. I have")]   # not the read-backs
        self.assertTrue(questions and all(h["action"] == "type" for h in questions))
        readbacks = [h for h in asks if h["text"].startswith("Thanks. I have")]
        self.assertTrue(readbacks and all(h["action"] == "confirm" for h in readbacks))
        self.assertTrue(all(a["action"] == "type" for a in agent.attempts if a["mode"] == "typed"))

    def test_mock_asr_features_and_u2r(self):
        o = RepairOutcomeModel(TestPolicies.TABLE)
        rng = random.Random(0)
        rows, y = TestEstimator()._data(400, rng)
        est = SlotErrorEstimator().fit(rows, y)
        customer, agent = _run(5, "u2r", MockASRChannel("noise", 5, seed=5), o, est)
        spoken = [a for a in agent.attempts if a["mode"] == "speech"]
        self.assertTrue(spoken and all(a["p_hat"] is not None and a["features"] for a in spoken))
        self.assertTrue(all(a["expected_costs"] for a in spoken))

    def test_slot_features(self):
        h = Heard("my name is varun kamath", words=[("my", .99), ("name", .99), ("is", .99),
                                                     ("varun", .5), ("kamath", .2)],
                  samples=["my name is varun kamath", "my name is baron kamath"])
        f = slot_features(h, "varun kamath")
        self.assertAlmostEqual(f["min_logprob"], float(np.log(0.2)))
        self.assertAlmostEqual(f["agreement"], 0.5)
        self.assertIsNone(slot_features(Heard("x", mode="typed"), "x"))


class TestMultiWOZ22Goals(unittest.TestCase):
    ORIGINAL = [{"dialogue_id": "PMUL1.json", "services": ["restaurant", "hotel"], "turns": [
        {"speaker": "USER", "utterance": "...", "frames": [
            {"service": "hotel", "state": {"slot_values": {"hotel-area": ["north"], "hotel-bookday": ["friday"]}}}]},
        {"speaker": "SYSTEM", "utterance": "...", "frames": [{"service": "hotel"}]},
        {"speaker": "USER", "utterance": "...", "frames": [
            {"service": "restaurant", "state": {"slot_values": {}}},
            {"service": "hotel", "state": {"slot_values": {
                "hotel-area": ["north"], "hotel-bookday": ["saturday"], "hotel-bookpeople": ["2"],
                "hotel-type": ["guest house"], "hotel-name": ["acorn guest house"],
                "hotel-pricerange": ["dontcare"]}}}]}]}]
    HF = {"dialogue_id": "SNG2.json", "services": ["restaurant"], "turns": {
        "speaker": [0, 1, 0], "utterance": ["a", "b", "c"],
        "frames": [{"service": ["restaurant"], "state": [{"slots_values": {
                        "slots_values_name": ["restaurant-food"], "slots_values_list": [["thai"]]}}]},
                   {"service": [], "state": []},
                   {"service": ["restaurant"], "state": [{"slots_values": {
                        "slots_values_name": ["restaurant-food", "restaurant-bookday", "restaurant-bookpeople",
                                              "restaurant-booktime"],
                        "slots_values_list": [["thai"], ["monday"], ["4"], ["19:30"]]}}]}]}}

    def test_both_layouts(self):
        from robot_customer.goal_builder import load_goals
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "train").mkdir()
            (Path(d) / "train" / "dialogues_001.json").write_text(json.dumps(self.ORIGINAL))
            (Path(d) / "hf.json").write_text(json.dumps(self.HF) + "\n")
            g = load_goals(Path(d) / "train")
            self.assertEqual(g, [{"source": "multiwoz22:PMUL1.json", "domain": "hotel",
                                  "slots": {"area": "north", "type": "guesthouse", "day": "saturday",
                                            "people": "2"}}])           # final state; dontcare dropped
            g = load_goals(Path(d) / "hf.json")
            self.assertEqual(g[0]["slots"], {"food": "thai", "day": "monday", "people": "4", "time": "19:30"})

    def test_real_files_if_present(self):
        from robot_customer.goal_builder import load_goals
        test = Path(__file__).resolve().parents[1] / "datasets/multiwoz/data/MultiWOZ_2.2/test"
        if not test.exists():
            self.skipTest("MultiWOZ 2.2 not downloaded")
        goals = load_goals(test)
        self.assertGreater(len(goals), 400)
        for seed in range(15):                 # every goal shape must run end to end
            goal = GoalBuilder(test).build(seed)
            customer = RobotCustomer(goal, ScriptedBrain())
            agent = U2RAgent(make_policy("accept"), RuleExtractor())
            ch = TextChannel()
            run_dialogue(customer, lambda pkg: agent.step(ch(pkg) if pkg else None), max_turns=40)
            self.assertTrue(score_dialogue(agent, customer, {"policy": "accept"})[1]["task_success"],
                            (seed, goal.slots, agent.final_state()))


class TestAudioChannelWiring(unittest.TestCase):
    """AudioChannel with stand-in TTS / Whisper (no models): hook, cache, replay safety."""

    class FakeTTS:
        def __init__(self):
            self.cache, self.calls = {}, 0

        def synth(self, text, voice):
            self.calls += 1
            return [0.1] * (1600 * max(1, len(text.split())))

        def __call__(self, text, voice, out_path):
            self.cache[str(out_path)] = self.synth(text, voice)
            return len(self.cache[str(out_path)]) / 16000

        def __deepcopy__(self, memo):
            return self

    class FakeASR:
        def __init__(self):
            self.seen = []

        def recognize(self, audio, seed=0, prompt=None):
            self.seen.append((len(audio), seed))
            return {"text": "It's Varun Kamath.", "words": [("It's", .9), ("Varun", .4), ("Kamath", .3)],
                    "samples": ["It's Varun Kamath."] * 3, "no_speech_prob": .01,
                    "compression_ratio": 1.1, "avg_logprob": -0.3}

        def __deepcopy__(self, memo):
            return self

    def test_turn_flow_and_replay_copy(self):
        import copy
        from unittest import mock
        from assistant_agent import audio as audio_mod
        tts, asr = self.FakeTTS(), self.FakeASR()
        with mock.patch.object(audio_mod, "_load_script") as ls:
            ls.return_value.estimate_blind_snr = lambda a: 25.0
            ch = audio_mod.AudioChannel(tts, asr, None, "clean", None, seed=3)
            goal = GoalBuilder().build(1)
            customer = RobotCustomer(goal, ScriptedBrain(), tts=tts)
            pkg = customer.respond({"text": "Can I have your name?", "action": "normal", "slot": "name"})
            self.assertGreater(pkg.audio_seconds, 0)                  # hook filled the length
            h = ch(pkg)
            self.assertEqual(tts.calls, 1)                            # reused the hook's audio
            self.assertEqual((h.text, h.snr_est, len(h.samples)), ("It's Varun Kamath.", 25.0, 3))
            twin = copy.deepcopy(ch)
            self.assertIs(twin.asr, asr)                              # models shared, not copied
            ch(pkg), twin(pkg)
            self.assertEqual(asr.seen[-1], asr.seen[-2])              # same random state -> same decode
        with self.assertRaises(ValueError):
            audio_mod.AudioChannel(tts, asr, None, "music", 5)        # noise needs MUSAN


class TestEndToEnd(unittest.TestCase):
    def test_fit_train_eval(self):
        import contextlib
        import io

        import run_agent
        from assistant_agent import train
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            common = ["--channel", "mock", "--n", "6", "--out", f"{d}/runs"]
            run_agent.main(["--phase", "fit", "--conditions", "clean", "noise:5", "--seeds", "0", "1",
                            "--logdir", f"{d}/fit", *common])
            train.main(["--attempts", f"{d}/fit/attempts.jsonl", "--replays", f"{d}/fit/replays.jsonl",
                        "--out", f"{d}/models", "--min-n", "5"])
            run_agent.main(["--policies", "u2r", "accept", "--conditions", "music:5", "--logdir", f"{d}/eval",
                            "--estimator", f"{d}/models/estimator.json",
                            "--outcomes", f"{d}/models/outcomes.json", *common])
            dlg = [json.loads(line) for line in open(f"{d}/eval/dialogues.jsonl")]
            self.assertEqual(len(dlg), 12)
            self.assertTrue((Path(d) / "eval" / "agent_prompts.txt").exists())
            # replays: every row has all four paired outcomes, in seconds
            reps = [json.loads(line) for line in open(f"{d}/fit/replays.jsonl")]
            self.assertTrue(reps)
            for r in reps:
                for A in ("ACCEPT", "CONFIRM", "SPELL", "TYPE"):
                    self.assertIn(r[f"final_wrong_{A}"], (0, 1))
                    self.assertGreaterEqual(r[f"effort_{A}"], 0.0)
                self.assertEqual(r["final_wrong_ACCEPT"], r["y"])
            self.assertEqual({json.loads(l)["seed"] for l in open(f"{d}/fit/dialogues.jsonl")}, {0, 1})
            # export for error_scripts
            fe = Path(d) / "eval" / "for_eval"
            goals = json.loads((fe / "goals.json").read_text())
            turns = [json.loads(l) for l in open(fe / "eval_turns.jsonl")]
            slots = [json.loads(l) for l in open(fe / "eval_slots.jsonl")]
            self.assertEqual({t["dialogue_id"] for t in turns}, set(goals))
            self.assertEqual({t["policy"] for t in turns}, {"U2R", "no_repair"})
            self.assertEqual({t["condition"] for t in turns}, {"music_5"})
            self.assertTrue(all(s["y"] in (0, 1) and s["error_type"] for s in slots))


if __name__ == "__main__":
    unittest.main()
