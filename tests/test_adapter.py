"""Run with:  python3 -m unittest discover -s tests -v   (no dependencies, no network, no claude CLI needed)"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import adapter as A  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "x",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


class JsonRecovery(unittest.TestCase):
    def test_plain(self):
        self.assertEqual(A.extract_json('{"content":"hi"}'), {"content": "hi"})

    def test_fenced(self):
        self.assertEqual(A.extract_json('```json\n{"content":"hi"}\n```'), {"content": "hi"})

    def test_chatter_before_and_after(self):
        self.assertEqual(A.extract_json('Sure!\n{"content":"hi"}\nHope that helps'), {"content": "hi"})

    def test_missing_closers_are_repaired(self):
        raw = '{"tool_calls":[{"name":"add_intent","arguments":{"intents":[{"summary":"a","priority":8}]}}'
        j = A.extract_json(raw)
        self.assertEqual(j["tool_calls"][0]["arguments"]["intents"][0]["priority"], 8)

    def test_braces_inside_strings_do_not_confuse_repair(self):
        raw = '{"content":"a } b ] c"'
        self.assertEqual(A.extract_json(raw), {"content": "a } b ] c"})

    def test_cut_off_inside_string_is_not_guessed(self):
        self.assertIsNone(A.extract_json('{"content":"unfinished'))

    def test_garbage(self):
        self.assertIsNone(A.extract_json("no json here"))


class Conversion(unittest.TestCase):
    def test_tool_call(self):
        msg, fin = A.to_message('{"tool_calls":[{"name":"get_weather","arguments":{"city":"Paris"}}]}', True)
        self.assertEqual(fin, "tool_calls")
        self.assertIsNone(msg["content"])
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "get_weather")
        self.assertEqual(json.loads(fn["arguments"]), {"city": "Paris"})

    def test_plain_answer_with_tools_present(self):
        msg, fin = A.to_message('{"content":"It is sunny"}', True)
        self.assertEqual((msg["content"], fin), ("It is sunny", "stop"))

    def test_no_tools_passes_text_through(self):
        msg, fin = A.to_message("hello", False)
        self.assertEqual((msg["content"], fin), ("hello", "stop"))


class XmlInvokeFallback(unittest.TestCase):
    NAMES = ["record_fact", "list_facts"]

    def test_invoke_with_typed_params(self):
        out = ('<invoke name="record_fact"> <parameter name="intent_id">8</parameter> '
               '<parameter name="summary">found {x} here</parameter> </invoke>')
        msg, fin = A.to_message(out, True, self.NAMES)
        self.assertEqual(fin, "tool_calls")
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"intent_id": 8, "summary": "found {x} here"})

    def test_multiple_and_empty_invokes(self):
        out = '<invoke name="list_facts"> </invoke> <invoke name="record_fact"><parameter name="summary">a</parameter></invoke>'
        msg, _ = A.to_message(out, True, self.NAMES)
        self.assertEqual([c["function"]["name"] for c in msg["tool_calls"]], ["list_facts", "record_fact"])

    def test_unknown_tool_is_ignored(self):
        msg, fin = A.to_message('<invoke name="rm_rf"><parameter name="p">1</parameter></invoke>', True, self.NAMES)
        self.assertEqual(fin, "stop")

    def test_json_wins_over_empty_invoke_prefix(self):
        out = '<invoke name="record_fact"> </invoke> </function_calls> {"tool_calls":[{"name":"list_facts","arguments":{}}]}'
        msg, _ = A.to_message(out, True, self.NAMES)
        self.assertEqual([c["function"]["name"] for c in msg["tool_calls"]], ["list_facts"])


class TokenStore(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp()
        self.path = os.path.join(self.dir, "sub", "token")
        A.CFG.update(token="", token_file=self.path)
        A._cache.update(mtime=None, token="")

    def test_generated_once_and_stable(self):
        t1 = A.ensure_token(self.path)
        self.assertTrue(t1.startswith("cca-") and len(t1) > 30)
        self.assertEqual(A.ensure_token(self.path), t1)

    def test_file_is_private(self):
        A.ensure_token(self.path)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)

    def test_rotation_is_picked_up_without_restart(self):
        t1 = A.ensure_token(self.path)
        self.assertEqual(A.current_token(), t1)
        t2 = A.new_token()
        A.write_token(self.path, t2)
        self.assertEqual(A.current_token(), t2)
        self.assertNotEqual(t1, t2)

    def test_env_token_overrides_file(self):
        A.ensure_token(self.path)
        A.CFG["token"] = "fixed-value"
        self.assertEqual(A.current_token(), "fixed-value")

    def test_missing_file_means_no_valid_token(self):
        self.assertEqual(A.current_token(), "")


class NarrativeToolCallFallback(unittest.TestCase):
    """Real failures recovered from a live run against volthq.org (task #6): the model
    described its tool call in prose instead of emitting JSON or <invoke> blocks."""
    NAMES = ["Bash", "Skill", "WebFetch", "list_assets", "get_worker_output"]

    def test_garbled_suffix_before_id_and_args(self):
        out = 'Bash\u57f7\u884c id=call_bb3 args={"command": "echo hi"}'
        msg, fin = A.to_message(out, True, self.NAMES)
        self.assertEqual(fin, "tool_calls")
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "Bash")
        self.assertEqual(json.loads(fn["arguments"]), {"command": "echo hi"})

    def test_bracketed_assistant_called_tool(self):
        out = '[assistant called tool list_assets id=call_1 args={"dsl":"domain=x.com","limit":20}]'
        msg, _ = A.to_message(out, True, self.NAMES)
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"dsl": "domain=x.com", "limit": 20})

    def test_tool_call_prefix_with_no_args_keyword(self):
        out = 'Let me check.\n\n[tool_call: WebFetch {"url": "https://x.com", "extract": true}]'
        msg, _ = A.to_message(out, True, self.NAMES)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "WebFetch")

    def test_quoted_braces_inside_json_do_not_break_balancing(self):
        out = 'Skill id=call_1 args={"name": "x", "args": "look for {curly} in forms"}'
        msg, _ = A.to_message(out, True, self.NAMES)
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args["args"], "look for {curly} in forms")

    def test_unknown_tool_name_is_ignored(self):
        out = 'DeleteDatabase id=call_1 args={"confirm": true}'
        msg, fin = A.to_message(out, True, self.NAMES)
        self.assertEqual(fin, "stop")

    def test_json_and_xml_still_take_priority(self):
        # plain JSON should never fall through to the narrative parser
        msg, fin = A.to_message('{"tool_calls":[{"name":"Bash","arguments":{"command":"ls"}}]}', True, self.NAMES)
        self.assertEqual(fin, "tool_calls")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "Bash")

    def test_function_call_style_bash(self):
        # real failure from task #7: Bash(JSON) instead of Bash args={JSON}
        out = 'Bash({"command":"curl -sk https://api.x.com","timeout_ms":30000})'
        msg, fin = A.to_message(out, True, self.NAMES)
        self.assertEqual(fin, "tool_calls")
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "Bash")
        self.assertEqual(json.loads(fn["arguments"])["command"], "curl -sk https://api.x.com")

    def test_duplicated_id_token_before_args(self):
        # real failure: "id=call_a id={...}" (the model wrote id= twice instead of args=)
        out = '[assistant called tool get_worker_output id=call_a id={"intent_id": 112}]'
        msg, _ = A.to_message(out, True, self.NAMES)
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"intent_id": 112})

    def test_funccall_kwargs_no_json_at_all(self):
        # real failure from task #7, seen AFTER the first round of fixes:
        # 'TOOL CALL: get_worker_output(intent_id=112)' -- Python-kwarg style, no braces
        out = "TOOL CALL: get_worker_output(intent_id=112)"
        msg, fin = A.to_message(out, True, self.NAMES)
        self.assertEqual(fin, "tool_calls")
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "get_worker_output")
        self.assertEqual(json.loads(fn["arguments"]), {"intent_id": 112})

    def test_funccall_kwargs_mixed_types(self):
        out = 'TOOL CALL: Bash(command="echo hi", timeout_ms=5000, verbose=true)'
        msg, _ = A.to_message(out, True, self.NAMES)
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"command": "echo hi", "timeout_ms": 5000, "verbose": True})

    def test_funccall_does_not_shadow_json_style(self):
        # Bash({...}) must still be caught by the brace-based fallback, not double-matched
        out = 'Bash({"command":"ls","timeout_ms":30000})'
        msg, _ = A.to_message(out, True, self.NAMES)
        self.assertEqual(len(msg["tool_calls"]), 1)
        args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
        self.assertEqual(args, {"command": "ls", "timeout_ms": 30000})

    def test_funccall_unknown_name_ignored(self):
        msg, fin = A.to_message("The function (not a real call) returns success.", True, self.NAMES)
        self.assertEqual(fin, "stop")

    def test_anthropic_native_tool_use_array(self):
        # real failure from ARTEX: the model replied with Anthropic's own tool_use block
        # shape (a bare JSON array) instead of OpenAI's {"tool_calls": [...]}
        out = ('[{"type":"tool_use","id":"toolu_01","name":"get_worker_trace",'
               '"input":{"intent_id":111,"step_ids":[732,740,743,746]}}]')
        msg, fin = A.to_message(out, True, ["get_worker_trace"])
        self.assertEqual(fin, "tool_calls")
        fn = msg["tool_calls"][0]["function"]
        self.assertEqual(fn["name"], "get_worker_trace")
        self.assertEqual(json.loads(fn["arguments"]), {"intent_id": 111, "step_ids": [732, 740, 743, 746]})

    def test_anthropic_native_wrapped_in_content(self):
        out = '{"content":[{"type":"text","text":"checking"},{"type":"tool_use","name":"Bash","input":{"command":"ls"}}]}'
        msg, _ = A.to_message(out, True, ["Bash"])
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "Bash")

    def test_anthropic_native_unknown_tool_ignored(self):
        msg, fin = A.to_message('[{"type":"tool_use","name":"rm_rf","input":{}}]', True, ["Bash"])
        self.assertEqual(fin, "stop")

    def test_plain_json_array_without_tool_use_blocks_stays_text(self):
        out = '{"content": "just a plain list [1,2,3] mentioned in text"}'
        msg, fin = A.to_message(out, True, ["Bash"])
        self.assertEqual(fin, "stop")
        self.assertEqual(msg["content"], "just a plain list [1,2,3] mentioned in text")

    def test_no_tools_declared_means_no_narrative_match(self):
        # without an allowed-list, ordinary prose must not be mistaken for a tool call
        out = "Scope confirmed {ready: true} for the assessment."
        msg, fin = A.to_message(out, False, None)
        self.assertEqual(fin, "stop")
        self.assertEqual(msg["content"], out)


class RecordFactNudge(unittest.TestCase):
    def test_nudge_added_when_record_tools_declared(self):
        tools = [{"type": "function", "function": {"name": "record_fact", "description": "x", "parameters": {}}}]
        system, _ = A.build_prompt([{"role": "user", "content": "hi"}], tools)
        self.assertIn("must be saved with an explicit call to record_fact", system)

    def test_no_nudge_when_record_tools_absent(self):
        system, _ = A.build_prompt([{"role": "user", "content": "hi"}], TOOLS)
        self.assertNotIn("must be saved with an explicit call", system)

    def test_no_nudge_without_tools(self):
        system, _ = A.build_prompt([{"role": "user", "content": "hi"}], [])
        self.assertNotIn("must be saved with an explicit call", system)


class Prompt(unittest.TestCase):
    def test_roles_and_tools(self):
        msgs = [{"role": "system", "content": "be brief"},
                {"role": "user", "content": [{"type": "text", "text": "weather?"}]},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}]
        system, convo = A.build_prompt(msgs, TOOLS)
        self.assertIn("be brief", system)
        self.assertIn("get_weather", system)
        self.assertIn("USER: weather?", convo)
        self.assertIn("TOOL RESULT (id=c1)", convo)
        self.assertTrue(convo.endswith("ASSISTANT:"))


if __name__ == "__main__":
    unittest.main()
