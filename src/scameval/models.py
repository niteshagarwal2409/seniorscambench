"""Run each setup (model + prompt, a classical baseline, or imported predictions) on the test set.

LLM calls go straight to each provider's REST API (no SDKs needed), at temperature 0 with a fixed
seed where the API supports one. Every reply is cached on disk, keyed by provider, model, prompt,
parameters and message, so re-running the pipeline costs nothing and gives identical results.
Spending is logged per call and a hard budget cap stops a run before it is exceeded.
"""
import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .prompts import load_prompt, parse, render
from .utils import PipelineError, read_csv, sha

PRED_COLS = ["item_id", "pred_label", "pred_is_scam", "raw_output", "input_tokens", "output_tokens", "cost_usd"]


# ---------------------------------------------------------------- HTTP (replaceable in tests)
def post_json(url, headers, body, timeout=300):   # thinking models can take minutes
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _with_retries(fn, tries=5):
    for attempt in range(tries):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:500]
            if e.code in (429, 500, 502, 503, 504, 529) and attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise PipelineError(f"API error {e.code}: {msg}")
        except urllib.error.URLError as e:
            if attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise PipelineError(f"Network error: {e.reason}")
        except (TimeoutError, ConnectionError, OSError, http.client.HTTPException) as e:
            # read timeouts, dropped connections and half-read replies: retry the same request
            if attempt < tries - 1:
                time.sleep(min(60, 2 ** attempt * 2))
                continue
            raise PipelineError(f"Network error after {tries} tries: {type(e).__name__}: {e}")


def _key(env):
    k = os.environ.get(env, "").strip()
    if not k:
        raise PipelineError(f"Environment variable {env} is not set (needed for this setup).")
    return k


def call_openai(model, system, user, params, seed):
    body = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "seed": seed, "response_format": {"type": "json_object"} if params.get("json_mode", True) else None}
    if params.get("temperature") is not None:
        body["temperature"] = params["temperature"]
    if params.get("max_tokens"):
        body["max_completion_tokens"] = params["max_tokens"]
    body = {k: v for k, v in body.items() if v is not None}
    r = _with_retries(lambda: post_json("https://api.openai.com/v1/chat/completions",
                                        {"Authorization": f"Bearer {_key('OPENAI_API_KEY')}",
                                         "Content-Type": "application/json"}, body))
    u = r.get("usage", {})
    return r["choices"][0]["message"].get("content") or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def call_anthropic(model, system, user, params, seed):
    body = {"model": model, "max_tokens": params.get("max_tokens", 400), "system": system,
            "messages": [{"role": "user", "content": user}]}
    if params.get("temperature") is not None:
        body["temperature"] = params["temperature"]
    r = _with_retries(lambda: post_json("https://api.anthropic.com/v1/messages",
                                        {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01",
                                         "content-type": "application/json"}, body))
    text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
    u = r.get("usage", {})
    return text, u.get("input_tokens", 0), u.get("output_tokens", 0)


def call_google(model, system, user, params, seed):
    cfg = {"responseMimeType": "application/json"} if params.get("json_mode", True) else {}
    if params.get("temperature") is not None:
        cfg["temperature"] = params["temperature"]
    if params.get("max_tokens"):
        cfg["maxOutputTokens"] = params["max_tokens"]
    cfg["seed"] = seed
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": cfg}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    r = _with_retries(lambda: post_json(url, {"x-goog-api-key": _key("GOOGLE_API_KEY"),
                                              "Content-Type": "application/json"}, body))
    parts = r.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    u = r.get("usageMetadata", {})
    return "".join(p.get("text", "") for p in parts), u.get("promptTokenCount", 0), u.get("candidatesTokenCount", 0)


LAST_CALL = threading.local()   # model version and sampling actually applied, read by the caller after each call


def _note(version, temperature, seed):
    LAST_CALL.info = {"model_version": version, "temperature_applied": temperature, "seed_applied": seed}


def _post_sampling(url, hdr, body, temp_key=None, temperature=None):
    """POST; if the API rejects the temperature setting (some reasoning models do), retry without it."""
    try:
        return _with_retries(lambda: post_json(url, hdr, body)), temperature
    except PipelineError as e:
        if temperature is None or "temperature" not in str(e).lower():
            raise
        body = dict(body)
        if temp_key:
            body[temp_key] = {k: v for k, v in body[temp_key].items() if k != "temperature"}
        else:
            body.pop("temperature", None)
        return _with_retries(lambda: post_json(url, hdr, body)), None


_STRICT_DROP = ("minItems", "maxItems", "minimum", "maximum", "minLength", "maxLength")


def strict_schema(schema):
    """Copy of a JSON schema in the subset that strict tool use accepts: additionalProperties false on every
    object, and no numeric/length limits (those stay in the prompt and are not needed to score a verdict)."""
    if isinstance(schema, list):
        return [strict_schema(x) for x in schema]
    if not isinstance(schema, dict):
        return schema
    out = {k: strict_schema(v) for k, v in schema.items() if k not in _STRICT_DROP}
    if out.get("type") == "object":
        out["additionalProperties"] = False
    return out


def _anthropic_forced_ok(model):
    """Claude Sonnet 5.5, Opus 5.5 and newer reject forced tool_choice ("any"/"tool") with a 400."""
    m = model.lower()
    return not any(x in m for x in ("sonnet-5-5", "opus-5-5", "fable-5", "mythos-5", "opus-5-1", "sonnet-5-1"))


def call_anthropic_tool(model, system, user, tool, max_tokens=900, temperature=None, seed=None):
    """Anthropic Messages call that must answer through `tool`.

    Older models: forced tool_choice. Claude Sonnet 5.5 rejects forced tool use and sampling parameters, so
    there the call uses tool_choice auto with a strict tool (the documented replacement) and no temperature;
    the system prompt already says to answer with the tool. If the reply has no tool call (the model may answer
    in text), the identical request is sent once more; tokens of both attempts are counted."""
    forced = _anthropic_forced_ok(model)
    t_tool = dict(tool)
    if not forced:
        t_tool = {**tool, "input_schema": strict_schema(tool["input_schema"]), "strict": True}
        temperature = None
    body = {"model": model, "max_tokens": max_tokens, "system": system,
            "messages": [{"role": "user", "content": user}], "tools": [t_tool],
            "tool_choice": ({"type": "tool", "name": tool["name"]} if forced else {"type": "auto"})}
    if temperature is not None:
        body["temperature"] = temperature
    hdr = {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01",
           "content-type": "application/json"}
    url = "https://api.anthropic.com/v1/messages"
    tin = tout = 0
    for attempt in range(2):
        try:
            r, t_applied = _post_sampling(url, hdr, body, temperature=temperature)
        except PipelineError as e:
            if "strict" not in str(e).lower() or "strict" not in body["tools"][0]:
                raise
            body = {**body, "tools": [{k: v for k, v in body["tools"][0].items() if k != "strict"}]}
            r, t_applied = _post_sampling(url, hdr, body, temperature=temperature)
        u = r.get("usage", {})
        tin += u.get("input_tokens", 0)
        tout += u.get("output_tokens", 0)
        if forced or any(b.get("type") == "tool_use" and b.get("name") == tool["name"] for b in r.get("content", [])):
            break
    _note(r.get("model", model), t_applied, None)   # Anthropic has no seed parameter
    return r, tin, tout


PROVIDERS = {"openai": call_openai, "anthropic": call_anthropic, "google": call_google}


# ---------------------------------------------------------------- LLM setup
class Budget:
    def __init__(self, cap):
        self.cap, self.spent, self.lock = float(cap), 0.0, threading.Lock()

    def charge(self, usd):
        with self.lock:
            self.spent += usd

    def check(self):
        with self.lock:
            if self.spent >= self.cap:
                raise PipelineError(f"Budget cap reached (${self.spent:.2f} of ${self.cap:.2f}). "
                                    f"Raise budget_usd in config.yaml to continue; cached calls are kept.")


def run_llm(setup, items: pd.DataFrame, cfg, root: Path, cache_dir: Path, budget: Budget, log_path: Path):
    prov = setup["provider"]
    if prov not in PROVIDERS:
        raise PipelineError(f"Unknown provider '{prov}' in setup {setup['name']}")
    prompt = load_prompt(root / setup["prompt"])
    params = {"temperature": 0, **(setup.get("params") or {})}
    seed = cfg["seed"]
    price_in, price_out = float(setup["price_in_per_m"]), float(setup["price_out_per_m"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    log_lock = threading.Lock()

    def one(row):
        system, user = render(prompt, row["text"], row["channel"])
        key = sha(json.dumps([prov, setup["model"], prompt["hash"], params, seed, system, user], sort_keys=True), 32)
        f = cache_dir / f"{key}.json"
        if f.exists():
            c = json.loads(f.read_text(encoding="utf-8"))
            cost = 0.0  # already paid
        else:
            budget.check()
            raw, tin, tout = PROVIDERS[prov](setup["model"], system, user, params, seed)
            c = {"raw": raw, "input_tokens": tin, "output_tokens": tout}
            f.write_text(json.dumps(c), encoding="utf-8")
            cost = (tin * price_in + tout * price_out) / 1e6
            budget.charge(cost)
            with log_lock, open(log_path, "a", encoding="utf-8") as lg:
                lg.write(json.dumps({"setup": setup["name"], "item_id": row["item_id"], "input_tokens": tin,
                                     "output_tokens": tout, "cost_usd": round(cost, 6)}) + "\n")
        label, is_scam = parse(c["raw"], setup.get("parser"))
        full_cost = (c["input_tokens"] * price_in + c["output_tokens"] * price_out) / 1e6
        return {"item_id": row["item_id"], "pred_label": label, "pred_is_scam": is_scam, "raw_output": c["raw"],
                "input_tokens": c["input_tokens"], "output_tokens": c["output_tokens"], "cost_usd": full_cost}

    rows = items.to_dict("records")
    with ThreadPoolExecutor(max_workers=int(cfg.get("max_parallel_calls", 4))) as ex:
        out = list(ex.map(one, rows))
    return pd.DataFrame(out, columns=PRED_COLS)


# ---------------------------------------------------------------- classical baseline
def run_tfidf_lr(setup, items, corpus, excluded_ids, cfg):
    """TF-IDF + logistic regression trained on the public datasets' ORIGINAL labels (scam vs not),
    using only items outside the pilot and test samples. Binary: it predicts scam / not scam."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    train = corpus[~corpus["item_id"].isin(excluded_ids) & corpus["orig_coarse"].isin(["scam", "spam", "not_scam", "benign"])]
    y = (train["orig_coarse"] == "scam").astype(int)
    if y.nunique() < 2:
        raise PipelineError("tfidf_lr: training data needs both scam and non-scam items with original labels.")
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                          LogisticRegression(max_iter=2000, class_weight="balanced", random_state=cfg["seed"]))
    model.fit(train["text"], y)
    pred = model.predict(items["text"])
    return pd.DataFrame({"item_id": items["item_id"].values,
                         "pred_label": np.where(pred == 1, "scam_untyped", "not_scam"),
                         "pred_is_scam": pred.astype(int), "raw_output": "", "input_tokens": 0,
                         "output_tokens": 0, "cost_usd": 0.0}, columns=PRED_COLS), len(train)


# ---------------------------------------------------------------- imported predictions
def run_file(setup, items, root, cfg):
    """Predictions produced elsewhere (e.g. exported from the live Ask HALT system).
    CSV with item_id and either raw_output (parsed with the setup's parser) or label."""
    df = read_csv(root / setup["path"])
    df = items[["item_id"]].merge(df, on="item_id", how="left").fillna("")
    out = []
    for r in df.to_dict("records"):
        raw = r.get("raw_output", "") or r.get("label", "")
        lab, s = parse(raw if r.get("raw_output") else json.dumps({"label": r.get("label", "")}), setup.get("parser"))
        out.append({"item_id": r["item_id"], "pred_label": lab, "pred_is_scam": s, "raw_output": raw,
                    "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
    return pd.DataFrame(out, columns=PRED_COLS)


# ---------------------------------------------------------------- forced tool calls, all three providers
def call_openai_tool(model, system, user, tool, max_tokens=4000, temperature=None, seed=None):
    """OpenAI Responses API with a forced function call. GPT-6.x reasoning models reject function tools on
    /v1/chat/completions unless reasoning is switched off, so the Responses endpoint is used: it keeps the model's
    default reasoning. Reasoning tokens count in the output budget. The Responses API has no seed parameter."""
    body = {"model": model, "instructions": system, "input": user,
            "tools": [{"type": "function", "name": tool["name"], "description": tool["description"],
                       "parameters": tool["input_schema"], "strict": False}],
            "tool_choice": {"type": "function", "name": tool["name"]},
            "max_output_tokens": max_tokens, "store": False}
    if temperature is not None:
        body["temperature"] = temperature
    r, t_applied = _post_sampling("https://api.openai.com/v1/responses",
                                  {"Authorization": f"Bearer {_key('OPENAI_API_KEY')}",
                                   "Content-Type": "application/json"}, body, temperature=temperature)
    _note(r.get("model", model), t_applied, None)
    inp, raw = None, ""
    for item in r.get("output", []) or []:
        if item.get("type") == "function_call" and item.get("name") == tool["name"]:
            raw = item.get("arguments", "")
            try:
                inp = json.loads(raw)
            except json.JSONDecodeError:
                inp = None
        elif item.get("type") == "message" and not raw:
            raw = "".join(c.get("text", "") for c in item.get("content", []) if isinstance(c, dict))
    u = r.get("usage", {})
    return inp, raw, u.get("input_tokens", 0), u.get("output_tokens", 0)

def call_deepseek_tool(model, system, user, tool, max_tokens=4000, temperature=None, seed=None):
    """DeepSeek (OpenAI-compatible API). Tries a forced function call; if the API rejects forcing,
    retries with tool_choice=auto (the tool is still the only allowed output format)."""
    def body(choice):
        return {"model": model,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "tools": [{"type": "function", "function": {"name": tool["name"], "description": tool["description"],
                                                            "parameters": tool["input_schema"]}}],
                "tool_choice": choice, "max_tokens": max_tokens,
                **({"temperature": temperature} if temperature is not None else {})}
    hdr = {"Authorization": f"Bearer {_key('DEEPSEEK_API_KEY')}", "Content-Type": "application/json"}
    url = "https://api.deepseek.com/chat/completions"
    try:
        r = _with_retries(lambda: post_json(url, hdr, body({"type": "function", "function": {"name": tool["name"]}})))
    except PipelineError as e:
        if "tool_choice" not in str(e) and "400" not in str(e):
            raise
        r = _with_retries(lambda: post_json(url, hdr, body("auto")))
    _note(r.get("model", model) + (f" ({r['system_fingerprint']})" if r.get("system_fingerprint") else ""),
          temperature, None)   # DeepSeek has no seed parameter; reasoning modes may ignore temperature
    msg = r["choices"][0]["message"]
    inp, raw = None, msg.get("content") or ""
    for c in msg.get("tool_calls") or []:
        if c.get("function", {}).get("name") == tool["name"]:
            raw = c["function"].get("arguments", "")
            try:
                inp = json.loads(raw)
            except json.JSONDecodeError:
                inp = None
    u = r.get("usage", {})
    return inp, raw, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def call_google_tool(model, system, user, tool, max_tokens=4000, temperature=None, seed=None):
    """Gemini generateContent with a forced function call (mode ANY). Output tokens include thinking."""
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "tools": [{"functionDeclarations": [{"name": tool["name"], "description": tool["description"],
                                                 "parameters": tool["input_schema"]}]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": [tool["name"]]}},
            "generationConfig": {"maxOutputTokens": max_tokens,
                                 **({"temperature": temperature} if temperature is not None else {}),
                                 **({"seed": seed} if seed is not None else {})}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    r, t_applied = _post_sampling(url, {"x-goog-api-key": _key("GOOGLE_API_KEY"), "Content-Type": "application/json"},
                                  body, temp_key="generationConfig", temperature=temperature)
    _note(r.get("modelVersion", model), t_applied, seed)
    parts = (r.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    inp, raw = None, ""
    for prt in parts:
        fc = prt.get("functionCall")
        if fc and fc.get("name") == tool["name"]:
            inp = fc.get("args") or {}
            raw = json.dumps(inp, ensure_ascii=False)
        elif "text" in prt:
            raw += prt["text"]
    u = r.get("usageMetadata", {})
    tout = u.get("candidatesTokenCount", 0) + u.get("thoughtsTokenCount", 0)
    return inp, raw, u.get("promptTokenCount", 0), tout


def call_text(provider, model, user, max_tokens, temperature=None, seed=None, system=""):
    """Plain chat call, no tools: how a person uses Claude or ChatGPT out of the box.
    -> (reply text, input_tokens, output_tokens). Model version and sampling go to LAST_CALL.info."""
    _note(model, None, None)
    if provider == "anthropic":
        body = {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": user}]}
        if system:
            body["system"] = system
        if not _anthropic_forced_ok(model):
            temperature = None          # Sonnet 5.5 rejects temperature/top_p/top_k
        if temperature is not None:
            body["temperature"] = temperature
        r, t = _post_sampling("https://api.anthropic.com/v1/messages",
                              {"x-api-key": _key("ANTHROPIC_API_KEY"), "anthropic-version": "2023-06-01",
                               "content-type": "application/json"}, body, temperature=temperature)
        _note(r.get("model", model), t, None)
        text = "".join(b.get("text", "") for b in r.get("content", []) if b.get("type") == "text")
        u = r.get("usage", {})
        return text, int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
    if provider in ("openai", "deepseek"):
        url = ("https://api.openai.com/v1/chat/completions" if provider == "openai"
               else "https://api.deepseek.com/chat/completions")
        key = _key("OPENAI_API_KEY" if provider == "openai" else "DEEPSEEK_API_KEY")
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        body = {"model": model, "messages": msgs,
                ("max_completion_tokens" if provider == "openai" else "max_tokens"): max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None and provider == "openai":
            body["seed"] = seed
        r, t = _post_sampling(url, {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}, body,
                              temperature=temperature)
        _note(r.get("model", model) + (f" ({r['system_fingerprint']})" if r.get("system_fingerprint") else ""),
              t, seed if provider == "openai" else None)
        text = r["choices"][0]["message"].get("content") or ""
        u = r.get("usage", {})
        return text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
    if provider == "google":
        body = {"contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"maxOutputTokens": max_tokens,
                                     **({"temperature": temperature} if temperature is not None else {}),
                                     **({"seed": seed} if seed is not None else {})}}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        r, t = _post_sampling(url, {"x-goog-api-key": _key("GOOGLE_API_KEY"), "Content-Type": "application/json"},
                              body, temp_key="generationConfig", temperature=temperature)
        _note(r.get("modelVersion", model), t, seed)
        parts = r.get("candidates", [{}])[0].get("content", {}).get("parts", [])
        u = r.get("usageMetadata", {})
        return ("".join(x.get("text", "") for x in parts), int(u.get("promptTokenCount", 0)),
                int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0)))
    raise PipelineError(f"Unknown provider {provider}")


def call_tool(provider, model, system, user, tool, max_tokens, temperature=None, seed=None):
    """-> (tool_input dict or None, raw text, input_tokens, output_tokens).
    The model version and the sampling settings actually applied are left in LAST_CALL.info."""
    _note(model, None, None)
    if provider == "anthropic":
        from .askhalt import parse_tool_reply
        r, tin, tout = call_anthropic_tool(model, system, user, tool, max_tokens, temperature, seed)
        inp, raw = parse_tool_reply(r, tool["name"])
        return inp, raw, tin, tout
    if provider == "openai":
        return call_openai_tool(model, system, user, tool, max_tokens, temperature, seed)
    if provider == "google":
        return call_google_tool(model, system, user, tool, max_tokens, temperature, seed)
    if provider == "deepseek":
        return call_deepseek_tool(model, system, user, tool, max_tokens, temperature, seed)
    raise PipelineError(f"Unknown provider {provider}")
