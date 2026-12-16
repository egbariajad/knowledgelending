"""Every model call (Gemma 4 31B through the Gemini API): request, cache, log, rate limit and retries.
A call whose request is already in <run>/cache/ is answered from there; every call is logged to <run>/calls.jsonl."""
import hashlib
import json
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import config
from prompts import SYSTEM_PROMPT, repair_message

LOCK = threading.Lock()
_window = deque()          # [start time, tokens] of the requests started in the last 60 seconds
_client = None


def _text(msg):
    c = msg["content"]
    return c if isinstance(c, str) else "".join(p["text"] for p in c if "text" in p and not p.get("thought"))


def _call(messages, schema, texts):
    global _client
    import httpx
    from google import genai
    from google.genai import types
    with LOCK:
        if _client is None:
            if not os.environ.get("GEMINI_API_KEY"):
                raise SystemExit("GEMINI_API_KEY is not set; set it in the environment before a real run.")
            _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"], http_options=types.HttpOptions(
                timeout=int(config.TIMEOUT_S * 1000), retry_options=types.HttpRetryOptions(
                    attempts=config.MAX_RETRIES + 1, initial_delay=10, max_delay=320, exp_base=2,
                    http_status_codes=[408, 429, 499, 500, 502, 503, 504])))
    est = sum(map(len, texts)) // 3 + 500
    while True:                                    # stay under the requests and tokens allowed per minute
        with LOCK:
            now = time.time()
            while _window and _window[0][0] <= now - 60:
                _window.popleft()
            if len(_window) < config.RPM and sum(e[1] for e in _window) + est <= config.TPM:
                entry = [now, est]
                _window.append(entry)
                break
        time.sleep(1)
    contents = [{"role": "user", "parts": [{"text": m["content"]}]} if m["role"] == "user"
                else {"role": "model", "parts": m["content"]} for m in messages]
    cfg = types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, max_output_tokens=config.MAX_TOKENS,
                                      response_mime_type="application/json", response_json_schema=schema)
    for retry in range(config.MAX_RETRIES + 1):
        try:
            resp = _client.models.generate_content(model=config.MODEL, contents=contents, config=cfg)
            break
        except (httpx.NetworkError, httpx.ProtocolError):      # network errors the SDK does not retry itself
            if retry == config.MAX_RETRIES:
                raise
            time.sleep(min(320, 10 * 2 ** retry))
    saved = resp.model_dump(mode="json", exclude_none=True, exclude={"sdk_http_response"})
    with LOCK:
        entry[1] = saved.get("usage_metadata", {}).get("total_token_count", entry[1])
    return saved


def ask(run_dir, meta, messages, schema, check):
    """Ask once; if the answer fails `check`, ask once more with the reason. `messages` grows with the exchange."""
    for attempt in (1, 2):
        texts = [SYSTEM_PROMPT] + [_text(m) for m in messages]
        key = hashlib.sha256(json.dumps([meta["experiment"], meta["world"], meta["arm"], 0, meta["round"], attempt,
                                         config.PROMPT_VERSION, config.MODEL, texts]).encode("utf-8")).hexdigest()
        path = run_dir / "cache" / (key + ".json")
        hit = path.exists()
        if hit:
            saved = json.loads(path.read_text())
        else:
            saved = _call(messages, schema, texts)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(saved))
        cand = saved["candidates"][0] if saved.get("candidates") else {}
        parts = cand.get("content", {}).get("parts", [])
        answer = "".join(p["text"] for p in parts if "text" in p and not p.get("thought"))
        stop = cand.get("finish_reason", "NO_CANDIDATE")
        if stop == "STOP":
            parsed, reason = check(answer)
        else:
            parsed, reason = None, ("the reply was cut off before it was complete" if stop == "MAX_TOKENS"
                                    else "the reply was a refusal")
        usage = saved.get("usage_metadata", {})
        row = {**{k: meta[k] for k in ("experiment", "world", "arm", "round")}, "attempt": attempt, "key": key,
               "cache_hit": hit, "model_returned": saved.get("model_version"), "stop_reason": stop,
               "input_tokens": usage.get("prompt_token_count", 0), "output_tokens": usage.get("candidates_token_count", 0),
               "timestamp_utc": datetime.now(timezone.utc).isoformat(), "system": SYSTEM_PROMPT,
               "messages": [{"role": m["role"], "text": t} for m, t in zip(messages, texts[1:])],
               "answer_text": answer, "parsed": parsed, "valid": parsed is not None, "invalid_reason": reason}
        with LOCK, open(run_dir / "calls.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if parts:
            messages.append({"role": "assistant", "content": parts})
        if parsed is not None or attempt == 2 or not parts:
            break
        messages.append({"role": "user", "content": repair_message(reason)})
    return {"valid": parsed is not None, "parsed": parsed, "invalid_reason": reason, "attempts": attempt}


def run_parallel(fn, jobs):
    with ThreadPoolExecutor(config.PARALLEL_RUNS) as ex:
        return list(ex.map(fn, jobs))


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
