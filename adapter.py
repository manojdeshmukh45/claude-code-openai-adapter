#!/usr/bin/env python3
"""claude-code-openai-adapter

A tiny, dependency-free OpenAI-compatible HTTP server that answers
`/v1/chat/completions` by running the locally installed, already logged-in
`claude` CLI in headless mode (`claude -p`).

Tool calling is *emulated*: the caller's tool definitions are placed in the
prompt and the model is told to answer with one JSON object, which is then
converted to OpenAI `tool_calls`. Replies are never streamed token by token; if a
client asks for `stream: true` the full answer is sent as a single SSE chunk.

See README.md for setup, configuration and limitations.
"""
import argparse
import hmac
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

__version__ = "0.2.0"

# --------------------------------------------------------------------------- config
CFG = {
    "token": "",            # fixed token from ADAPTER_TOKEN (overrides the token file)
    "token_file": "",       # where the generated token is stored
    "model": "sonnet",
    "timeout": 300,
    "claude_bin": "claude",
    "log_calls": "",       # path of a JSONL file; empty = do not log prompts/replies
}
SEM = threading.Semaphore(2)
MODELS = ("sonnet", "opus", "haiku")

TOOL_PROMPT = """You are the model behind an OpenAI-style chat API. You have NO tools of your own.
The caller's tools are listed below. Reply with EXACTLY ONE JSON object and nothing else:
  to call tools: {"tool_calls":[{"name":"<tool name>","arguments":{...}}]}
  to answer:     {"content":"<your answer text>"}
Never wrap the JSON in markdown fences. Only call tools from the list. Make sure every
bracket and brace is closed.

TOOLS:
"""


# --------------------------------------------------------------------------- token store
def default_token_file():
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(base, "claude-code-openai-adapter", "token")


def new_token():
    return "cca-" + secrets.token_hex(24)


def write_token(path, token):
    """Write the token atomically with mode 0600 (owner read/write only)."""
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    os.replace(tmp, path)


def read_token(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def ensure_token(path):
    """Return the stored token, generating and saving one on first use."""
    t = read_token(path)
    if not t:
        t = new_token()
        write_token(path, t)
    return t


_cache = {"mtime": None, "token": ""}


def current_token():
    """Token clients must present. ADAPTER_TOKEN wins; otherwise the token file,
    re-read whenever it changes, so `rotate` takes effect without a restart."""
    if CFG["token"]:
        return CFG["token"]
    try:
        m = os.stat(CFG["token_file"]).st_mtime_ns
    except FileNotFoundError:
        return ""
    if m != _cache["mtime"]:
        _cache.update(mtime=m, token=read_token(CFG["token_file"]))
    return _cache["token"]


# --------------------------------------------------------------------------- prompt building
def text_of(content):
    """OpenAI message content may be a string or a list of {type,text} parts."""
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


def build_prompt(messages, tools):
    """Return (system_prompt, conversation_prompt) for `claude -p`."""
    system, convo = [], []
    for m in messages:
        role, content = m.get("role"), text_of(m.get("content"))
        if role in ("system", "developer"):
            system.append(content)
        elif role == "assistant":
            text = content
            for call in m.get("tool_calls") or []:
                fn = call.get("function", {})
                text += "\n[assistant called tool %s id=%s args=%s]" % (
                    fn.get("name"), call.get("id"), fn.get("arguments"))
            convo.append("ASSISTANT: " + text.strip())
        elif role == "tool":
            convo.append("TOOL RESULT (id=%s):\n%s" % (m.get("tool_call_id"), content))
        else:
            convo.append("USER: " + content)
    sysmsg = "\n\n".join(system)
    if tools:
        defs = [t.get("function", t) for t in tools]
        names = {d["name"] for d in defs}
        listing = [{"name": d["name"], "description": d.get("description", ""),
                    "parameters": d.get("parameters", {})} for d in defs]
        sysmsg += "\n\n" + TOOL_PROMPT + json.dumps(listing)
        record_tools = names & {"record_fact", "report_finding"}
        if record_tools:
            sysmsg += ("\n\nIMPORTANT: a text summary is NOT saved anywhere. Any observation, "
                       "conclusion or result you want kept (including \"nothing found\" / negative "
                       "results) must be saved with an explicit call to %s before you stop or move on, "
                       "or it is lost." % " or ".join(sorted(record_tools)))
    return sysmsg, "\n\n".join(convo) + "\n\nASSISTANT:"


# --------------------------------------------------------------------------- JSON recovery
def repair_json(s):
    """Append any closing brackets/braces the model forgot (only outside strings).
    Returns None if the text ends inside a string (too risky to guess)."""
    stack, in_str, esc = [], False, False
    for ch in s:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    if in_str:
        return None
    return s + "".join(reversed(stack))


def extract_json(text):
    """Best-effort: parse the model reply as a JSON object. Tolerates code fences,
    leading/trailing chatter and missing closing brackets. Returns dict or None."""
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i:j + 1])
        except Exception:
            pass
    if i >= 0:
        fixed = repair_json(s[i:])
        if fixed:
            try:
                return json.loads(fixed)
            except Exception:
                return None
    return None


INVOKE_RE = re.compile(r'<invoke\s+name="([^"]+)"\s*>(.*?)</invoke>', re.S)
PARAM_RE = re.compile(r'<parameter\s+name="([^"]+)"\s*>(.*?)</parameter>', re.S)


def parse_invokes(text, allowed=None):
    """Models sometimes answer in the XML style  <invoke name="x"><parameter name="p">v</parameter></invoke>
    instead of the requested JSON. Convert that to the same {"tool_calls": [...]} shape.
    Parameter values that are valid JSON (numbers, arrays, objects) are decoded; the rest stay strings.
    Only tools in `allowed` (if given) are accepted."""
    calls = []
    for name, body in INVOKE_RE.findall(text):
        if allowed is not None and name not in allowed:
            continue
        args = {}
        for k, v in PARAM_RE.findall(body):
            v = v.strip()
            try:
                args[k] = json.loads(v)
            except Exception:
                args[k] = v
        calls.append({"name": name, "arguments": args})
    return calls


NARRATIVE_RE = re.compile(
    r'(?:\[?\s*(?:assistant called tool|tool_call:)\s*)?'  # optional wrapper/prefix
    r'([A-Za-z_][A-Za-z0-9_]{1,40})'                           # tool name
    r'(?:[^\x00-\x7f]{1,10})?'                                # optional garbled chars, e.g. a stray "執行"
    r'(?:\s*id=[^\s{]*)*'                                     # zero or more "id=call_xxx" tokens (seen duplicated)
    r'\s*(?:args\s*=\s*)?'                                   # optional "args="
    r'\(?\s*'                                                 # optional "(" (function-call style: Bash({...}))
    r'(\{)',                                                  # the JSON object itself starts here
    re.S)


def find_balanced_json(s, start):
    """s[start] must be '{'. Return the substring up to its matching '}' (respecting
    quoted strings), or None if the object is truncated/unbalanced."""
    depth, in_str, esc = 0, False, False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return s[start:i + 1]
    return None


FUNCCALL_RE = re.compile(r'\b([A-Za-z_][A-Za-z0-9_]{1,40})\(([^{}()]*)\)')


def parse_kwargs(argstr):
    """Parse 'a=1, b="x", c=true' (Python-kwarg style, no surrounding braces) into a dict.
    Values are decoded as JSON where possible (numbers/bool/null/quoted strings), else kept
    as the raw trimmed text."""
    args, cur, in_str, esc = {}, "", False, False
    parts = []
    for ch in argstr:
        if in_str:
            cur += ch
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur += ch
        elif ch == ",":
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    for part in parts:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k, v = k.strip(), v.strip()
        try:
            args[k] = json.loads(v)
        except Exception:
            args[k] = v.strip("'\"")
    return args


def parse_funccall_kwargs(text, allowed=None):
    """'ToolName(a=1, b="x")' with no JSON object at all (seen as 'TOOL CALL: name(...)').
    Only matches a declared tool name, and only args with no nested braces/parens, so this
    never collides with the JSON ('(' + '{...}') or narrative-brace fallbacks above."""
    calls = []
    for m in FUNCCALL_RE.finditer(text):
        name = m.group(1)
        if allowed is not None and name not in allowed:
            continue
        calls.append({"name": name, "arguments": parse_kwargs(m.group(2))})
    return calls


def parse_narrative_calls(text, allowed=None):
    """Some replies describe a tool call in prose instead of JSON or <invoke>, e.g.
    'Bash\u57f7\u884c id=call_x args={...}', '[assistant called tool X id=call_1 args={...}]',
    or '[tool_call: X {...}]'. Recover these as tool_calls. Only names in `allowed` (if given) match."""
    calls = []
    for m in NARRATIVE_RE.finditer(text):
        name = m.group(1)
        if allowed is not None and name not in allowed:
            continue
        brace_start = m.end() - 1
        blob = find_balanced_json(text, brace_start)
        if blob is None:
            blob = repair_json(text[brace_start:])
        if not blob:
            continue
        try:
            args = json.loads(blob)
        except Exception:
            continue
        calls.append({"name": name, "arguments": args})
    return calls


def anthropic_native_calls(j, allowed=None):
    """j may be the parsed JSON of an Anthropic-native reply: either a bare list of
    content blocks, or {"content": [...]}, with {"type": "tool_use", "name", "input"}
    blocks instead of OpenAI's {"tool_calls": [{"name", "arguments"}]}. Returns a list
    of {"name", "arguments"} dicts, or []."""
    blocks = j if isinstance(j, list) else (j.get("content") if isinstance(j, dict) else None)
    if not isinstance(blocks, list):
        return []
    calls = []
    for b in blocks:
        if not (isinstance(b, dict) and b.get("type") == "tool_use" and "name" in b):
            continue
        if allowed is not None and b["name"] not in allowed:
            continue
        calls.append({"name": b["name"], "arguments": b.get("input", {})})
    return calls


def to_message(out, has_tools, tool_names=None):
    """Convert the raw model text into an OpenAI message + finish_reason."""
    msg, finish = {"role": "assistant", "content": out}, "stop"
    if has_tools:
        allowed = set(tool_names) if tool_names else None
        j = extract_json(out)
        native_calls = anthropic_native_calls(j, allowed) if j is not None else []
        if native_calls:
            j = {"tool_calls": native_calls}
        if not (isinstance(j, dict) and j.get("tool_calls")):
            xml_calls = parse_invokes(out, allowed)
            if xml_calls:
                j = {"tool_calls": xml_calls}
            else:
                narrative_calls = parse_narrative_calls(out, allowed)
                if not narrative_calls:
                    narrative_calls = parse_funccall_kwargs(out, allowed)
                if narrative_calls:
                    j = {"tool_calls": narrative_calls}
        if isinstance(j, dict) and j.get("tool_calls"):
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_" + uuid.uuid4().hex[:16], "type": "function",
                 "function": {"name": c.get("name"),
                              "arguments": json.dumps(c.get("arguments", {}))}}
                for c in j["tool_calls"]]}
            finish = "tool_calls"
        elif isinstance(j, dict) and "content" in j:
            c = j["content"]
            msg["content"] = c if isinstance(c, str) else json.dumps(c)
    return msg, finish


# --------------------------------------------------------------------------- claude CLI
def run_claude(sysmsg, prompt, model):
    cmd = [CFG["claude_bin"], "-p", "--output-format", "json", "--tools", "",
           "--no-session-persistence", "--disable-slash-commands",
           "--strict-mcp-config", "--setting-sources", "", "--model", model]
    if sysmsg:
        cmd += ["--system-prompt", sysmsg]
    with SEM:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                           timeout=CFG["timeout"], cwd="/tmp")
    if r.returncode != 0:
        raise RuntimeError("claude exited %d: %s" % (r.returncode, (r.stderr or r.stdout)[:500]))
    d = json.loads(r.stdout)
    if d.get("is_error"):
        raise RuntimeError(str(d.get("result"))[:500])
    return d.get("result", ""), d.get("usage", {})


# --------------------------------------------------------------------------- HTTP
class Handler(BaseHTTPRequestHandler):
    server_version = "claude-code-openai-adapter/" + __version__

    def _json(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authed(self):
        tok = current_token()
        given = (self.headers.get("Authorization") or "").encode()
        if not tok or not hmac.compare_digest(given, ("Bearer " + tok).encode()):
            self._json(401, {"error": {"message": "unauthorized", "type": "auth_error"}})
            return False
        return True

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        if path == "/health":
            return self._json(200, {"status": "ok", "version": __version__})
        if not self._authed():
            return
        if path.endswith("/models"):
            return self._json(200, {"object": "list",
                                    "data": [{"id": m, "object": "model"} for m in MODELS]})
        self._json(404, {"error": {"message": "not found"}})

    def do_POST(self):
        if not self._authed():
            return
        if not self.path.split("?")[0].rstrip("/").endswith("/chat/completions"):
            return self._json(404, {"error": {"message": "not found (only /v1/chat/completions is implemented)"}})
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            tools = req.get("tools") or []
            model = req.get("model") or CFG["model"]
            sysmsg, prompt = build_prompt(req.get("messages", []), tools)
            out, usage = run_claude(sysmsg, prompt, model)
        except Exception as e:  # noqa: BLE001
            sys.stderr.write("[%s] upstream error: %s\n" % (time.strftime("%H:%M:%S"), str(e)[:400]))
            return self._json(502, {"error": {"message": str(e), "type": "upstream_error"}})
        if CFG["log_calls"]:
            with open(CFG["log_calls"], "a") as f:
                f.write(json.dumps({"ts": time.strftime("%H:%M:%S"), "model": model,
                                    "tools": [t.get("function", t).get("name") for t in tools],
                                    "prompt_tail": prompt[-600:], "raw_output": out}) + "\n")
        msg, finish = to_message(out, bool(tools), [t.get("function", t).get("name") for t in tools])
        pt = sum(usage.get(k, 0) for k in
                 ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        ct = usage.get("output_tokens", 0)
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:12], int(time.time())
        if req.get("stream"):
            return self._sse(cid, created, model, msg, finish, pt, ct)
        self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": model,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                         "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}})

    def _sse(self, cid, created, model, msg, finish, pt, ct):
        """Fake streaming: the whole answer in one delta, then a final chunk and [DONE]."""
        delta = dict(msg)
        if "tool_calls" in delta:
            delta["tool_calls"] = [dict(tc, index=i) for i, tc in enumerate(delta["tool_calls"])]
        chunks = [
            {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
            {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
             "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
             "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}},
        ]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        for c in chunks:
            self.wfile.write(("data: " + json.dumps(c) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))


def main():
    env = os.environ.get
    argv = sys.argv[1:]
    cmd = argv[0] if argv and argv[0] in ("serve", "token", "rotate") else "serve"
    if argv and argv[0] in ("serve", "token", "rotate"):
        argv = argv[1:]

    ap = argparse.ArgumentParser(
        prog="adapter.py [serve|token|rotate]",
        description="OpenAI-compatible endpoint backed by `claude -p`. "
                    "Commands: serve (default) runs the server; token prints the stored API key; "
                    "rotate generates a new key (a running server picks it up immediately).")
    ap.add_argument("--token-file", default=env("ADAPTER_TOKEN_FILE", default_token_file()),
                    help="where the API key is stored (default: %s)" % default_token_file())
    ap.add_argument("--host", default=env("ADAPTER_HOST", "127.0.0.1"), help="bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=int(env("ADAPTER_PORT", "8790")))
    ap.add_argument("--model", default=env("CLAUDE_MODEL", "sonnet"), help="default model alias")
    ap.add_argument("--timeout", type=int, default=int(env("CLAUDE_TIMEOUT", "300")), help="seconds per call")
    ap.add_argument("--max-parallel", type=int, default=int(env("MAX_PARALLEL", "2")))
    ap.add_argument("--claude-bin", default=env("CLAUDE_BIN", "claude"))
    ap.add_argument("--log-calls", default=env("ADAPTER_LOG_CALLS", ""),
                    help="append raw prompts/replies to this JSONL file (debug only; contains your data)")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)

    if cmd == "token":
        print(ensure_token(a.token_file))
        return
    if cmd == "rotate":
        t = new_token()
        write_token(a.token_file, t)
        print("New API key written to %s\n%s" % (a.token_file, t))
        print("A running server accepts it immediately and rejects the old one. Update your clients.")
        return

    fixed = env("ADAPTER_TOKEN", "")
    CFG.update(token=fixed, token_file=a.token_file, model=a.model, timeout=a.timeout,
               claude_bin=a.claude_bin, log_calls=a.log_calls)
    global SEM
    SEM = threading.Semaphore(max(1, a.max_parallel))
    if not fixed:
        existed = bool(read_token(a.token_file))
        ensure_token(a.token_file)

    print("claude-code-openai-adapter %s listening on http://%s:%d/v1" % (__version__, a.host, a.port), flush=True)
    if fixed:
        print("API key: taken from ADAPTER_TOKEN (rotation via the token file is disabled).", flush=True)
    else:
        print("API key %s in %s (mode 600).\n  Show it:   python3 adapter.py token\n  Rotate it: python3 adapter.py rotate"
              % ("loaded from" if existed else "generated and stored", a.token_file), flush=True)
    if a.host not in ("127.0.0.1", "localhost"):
        print("NOTE: bound to %s. Anyone who can reach this port and has the key can spend your Claude usage." % a.host, flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
