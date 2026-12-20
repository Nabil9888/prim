#!/usr/bin/env python3
"""A small local web demo for Prim. Uses only the Python standard library.

Run:
    python demo.py
    python demo.py --checkpoint checkpoints/prim_small.npz --port 8000
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from prim.checkpoint import load_checkpoint
from prim.generate import generate

MAX_BODY_BYTES = 64 * 1024

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Prim - a tiny language model</title>
<style>
  :root {
    --paper: #f3efe4;
    --ink: #20201d;
    --muted: #6d6a60;
    --line: #d5cfc0;
    --card: #fffdf7;
    --accent: #d9542b;
    --accent-dark: #b6401d;
    --mint: #cfe8d8;
    --green: #245b45;
    --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
    --sans: system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.5;
    background-image: radial-gradient(rgba(32, 32, 29, 0.055) 1px, transparent 1px);
    background-size: 18px 18px;
  }
  main { max-width: 1080px; margin: 0 auto; padding: 40px 22px 56px; }
  header { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between; gap: 18px; margin-bottom: 26px; }
  .eyebrow {
    display: inline-block; font-family: var(--mono); font-size: 12px; letter-spacing: 0.12em;
    text-transform: uppercase; background: var(--ink); color: var(--paper); padding: 5px 10px; border-radius: 4px; margin-bottom: 12px;
  }
  h1 { font-size: clamp(46px, 8vw, 84px); line-height: 0.9; margin: 0; letter-spacing: -0.05em; font-weight: 800; }
  h1 span { color: var(--accent); }
  .lede { max-width: 600px; margin: 12px 0 0; font-size: 18px; color: #45433c; }
  .specs { display: flex; flex-wrap: wrap; gap: 8px; font-family: var(--mono); font-size: 12px; }
  .specs span { border: 1px solid var(--line); background: var(--card); padding: 5px 9px; border-radius: 999px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; }
  .panel { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 22px; box-shadow: 0 10px 30px rgba(44, 39, 25, 0.06); }
  .panel h2 { margin: 0 0 14px; font-size: 13px; font-family: var(--mono); letter-spacing: 0.1em; text-transform: uppercase; color: var(--muted); }
  label.field-label { display: block; font-size: 13px; font-weight: 650; margin-bottom: 6px; }
  textarea {
    width: 100%; min-height: 132px; resize: vertical; border: 1.5px solid var(--line); border-radius: 10px;
    background: #fff; padding: 12px 13px; font: 16px/1.5 var(--sans); color: var(--ink);
  }
  textarea:focus, input:focus, button:focus-visible, .chip:focus-visible, .mode-option input:focus-visible + span {
    outline: 3px solid rgba(217, 84, 43, 0.35); outline-offset: 2px; border-color: var(--accent);
  }
  .chips { display: flex; flex-wrap: wrap; gap: 7px; margin: 10px 0 16px; }
  .chip {
    border: 1px solid var(--line); background: var(--paper); color: var(--ink); border-radius: 999px;
    padding: 5px 11px; font: 12.5px var(--sans); cursor: pointer;
  }
  .chip:hover { background: var(--mint); border-color: #a9cdb9; }
  .mode { display: inline-flex; border: 1px solid var(--line); border-radius: 10px; padding: 3px; gap: 3px; background: var(--paper); margin-bottom: 16px; }
  .mode-option { position: relative; cursor: pointer; }
  .mode-option input { position: absolute; opacity: 0; inset: 0; cursor: pointer; }
  .mode-option span { display: block; padding: 6px 12px; border-radius: 7px; font-size: 13px; font-weight: 600; color: var(--muted); }
  .mode-option input:checked + span { background: var(--ink); color: #fff; }
  .controls { display: grid; grid-template-columns: 1.4fr 0.8fr 0.9fr; gap: 14px; align-items: start; }
  .control-label { display: flex; justify-content: space-between; gap: 8px; font-size: 13px; font-weight: 650; margin-bottom: 6px; }
  .control-label output { font-family: var(--mono); font-weight: 500; color: var(--accent-dark); }
  input[type="range"] { width: 100%; accent-color: var(--accent); margin-top: 8px; }
  input[type="number"] {
    width: 100%; border: 1.5px solid var(--line); border-radius: 9px; padding: 8px 9px; background: #fff;
    font: 14px var(--mono); color: var(--ink);
  }
  .actions { display: flex; align-items: center; gap: 12px; margin-top: 20px; flex-wrap: wrap; }
  button.primary {
    border: 0; border-radius: 10px; background: var(--accent); color: #fff; padding: 12px 22px; font-size: 16px;
    font-weight: 700; cursor: pointer; box-shadow: 0 4px 0 var(--accent-dark); transition: transform 0.08s ease, box-shadow 0.08s ease;
  }
  button.primary:hover { filter: brightness(1.04); }
  button.primary:active { transform: translateY(3px); box-shadow: 0 1px 0 var(--accent-dark); }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  .hint { color: var(--muted); font-size: 13px; }
  .answer-wrap { position: relative; min-height: 270px; }
  #output {
    margin: 0; min-height: 270px; max-height: 520px; overflow: auto; white-space: pre-wrap; overflow-wrap: anywhere;
    background: var(--ink); color: #f6f1e5; border-radius: 10px; padding: 18px; font: 15px/1.65 var(--mono);
  }
  #output.placeholder { color: #aaa79e; }
  #output .cursor { display: inline-block; width: 8px; height: 1.1em; background: var(--accent); vertical-align: text-bottom; margin-left: 2px; animation: blink 1s steps(2, start) infinite; }
  @keyframes blink { to { visibility: hidden; } }
  .status { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; margin-top: 10px; font: 12px var(--mono); color: var(--muted); }
  .notice { margin-top: 20px; padding: 14px 16px; border-radius: 10px; background: var(--mint); border: 1px solid #a9cdb9; color: #183c2e; font-size: 14px; }
  .notice strong { font-weight: 750; }
  footer { margin-top: 20px; font-size: 13px; color: var(--muted); }
  code { font-family: var(--mono); background: rgba(32, 32, 29, 0.07); padding: 1px 5px; border-radius: 4px; }
  .error { color: #ffb4a2; }
  @media (max-width: 820px) {
    .grid { grid-template-columns: 1fr; }
    main { padding-top: 26px; }
    .controls { grid-template-columns: 1fr 1fr; }
    .controls .temp-control { grid-column: 1 / -1; }
  }
  @media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
  }
</style>
</head>
<body>
<main>
  <header>
    <div>
      <div class="eyebrow">Tiny language model / built from scratch</div>
      <h1>Prim<span>.</span></h1>
      <p class="lede">A small decoder-only transformer that learns next-token prediction from a bundled English corpus. No API. No pretrained weights.</p>
    </div>
    <div class="specs" aria-label="Model facts">
      <span>NumPy only</span><span>byte-level BPE</span><span>4 layers</span><span>runs on CPU</span>
    </div>
  </header>

  <div class="grid">
    <section class="panel" aria-labelledby="prompt-heading">
      <h2 id="prompt-heading">01 / Prompt</h2>

      <div class="mode" role="radiogroup" aria-label="Prompt mode">
        <label class="mode-option"><input type="radio" name="mode" value="ask" checked><span>Ask a question</span></label>
        <label class="mode-option"><input type="radio" name="mode" value="raw"><span>Continue text</span></label>
      </div>

      <label class="field-label" for="prompt" id="prompt-label">Your question</label>
      <textarea id="prompt" maxlength="1200" placeholder="What is the sun?" spellcheck="true">What is the sun?</textarea>

      <div class="chips" aria-label="Example prompts">
        <button class="chip" type="button" data-mode="ask" data-text="What is the sun?">What is the sun?</button>
        <button class="chip" type="button" data-mode="ask" data-text="What is Prim?">What is Prim?</button>
        <button class="chip" type="button" data-mode="ask" data-text="What is water made of?">What is water made of?</button>
        <button class="chip" type="button" data-mode="ask" data-text="What is two plus two?">What is two plus two?</button>
        <button class="chip" type="button" data-mode="raw" data-text="The little robot looked at the stars and said,">Continue a story</button>
      </div>

      <div class="controls">
        <div class="temp-control">
          <label class="control-label" for="temperature"><span>Temperature</span><output id="temperature-value" for="temperature">0.80</output></label>
          <input id="temperature" type="range" min="0" max="1.5" step="0.05" value="0.8">
        </div>
        <div>
          <label class="control-label" for="top-k"><span>Top-k</span></label>
          <input id="top-k" type="number" min="0" max="384" step="1" value="40" inputmode="numeric">
        </div>
        <div>
          <label class="control-label" for="max-tokens"><span>Max new tokens</span></label>
          <input id="max-tokens" type="number" min="1" max="240" step="1" value="100" inputmode="numeric">
        </div>
      </div>

      <div class="actions">
        <button class="primary" id="go" type="button">Generate</button>
        <span class="hint">Ctrl / Cmd + Enter also runs it. Top-k 0 disables filtering; temperature 0 is greedy.</span>
      </div>
    </section>

    <section class="panel" aria-labelledby="output-heading">
      <h2 id="output-heading">02 / Completion</h2>
      <div class="answer-wrap">
        <pre id="output" class="placeholder" aria-live="polite">Prim's answer will appear here.</pre>
      </div>
      <div class="status">
        <span id="status">Ready. Runs locally on CPU.</span>
        <span id="seed-label"></span>
      </div>
      <div class="notice"><strong>Honest limit:</strong> Prim is a tiny model, not a chatbot like ChatGPT. It repeats patterns from its small corpus. It cannot reason, browse, or know facts outside that corpus. Answers can be wrong or odd.</div>
    </section>
  </div>

  <footer>
    Trained from zero with hand-written forward and backward passes in <code>prim/</code>. Start the demo with <code>python demo.py</code>.
  </footer>
</main>

<script>
(() => {
  const $ = (id) => document.getElementById(id);
  const promptEl = $("prompt");
  const outputEl = $("output");
  const goEl = $("go");
  const statusEl = $("status");
  const seedEl = $("seed-label");
  const tempEl = $("temperature");
  const tempValue = $("temperature-value");
  let running = false;

  function currentMode() {
    return document.querySelector('input[name="mode"]:checked').value;
  }

  function syncMode() {
    const ask = currentMode() === "ask";
    $("prompt-label").textContent = ask ? "Your question" : "Text to continue";
    promptEl.placeholder = ask ? "What is the sun?" : "The little robot looked at the stars and said,";
  }

  function setBusy(busy) {
    running = busy;
    goEl.disabled = busy;
    goEl.textContent = busy ? "Thinking..." : "Generate";
  }

  async function run() {
    if (running) return;
    const text = promptEl.value.trim();
    if (!text) {
      outputEl.textContent = "Type a prompt first.";
      outputEl.classList.add("placeholder");
      return;
    }
    const mode = currentMode();
    const temperature = Number(tempEl.value);
    const topK = Math.max(0, Math.min(2000, Math.round(Number($("top-k").value) || 0)));
    const maxTokens = Math.max(1, Math.min(240, Math.round(Number($("max-tokens").value) || 100)));
    const seed = Math.floor(Math.random() * 2147483647);

    setBusy(true);
    outputEl.classList.remove("placeholder");
    outputEl.innerHTML = '<span class="cursor" aria-hidden="true"></span>';
    statusEl.textContent = "Generating on CPU...";
    seedEl.textContent = "seed " + seed;

    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, mode, temperature, top_k: topK, max_new_tokens: maxTokens, seed })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "The server could not generate text.");
      outputEl.textContent = data.completion || "(No new text was generated.)";
      statusEl.textContent = mode === "ask" ? "Answered from the tiny corpus." : "Continued your text.";
    } catch (error) {
      outputEl.innerHTML = "";
      const span = document.createElement("span");
      span.className = "error";
      span.textContent = "Error: " + error.message;
      outputEl.appendChild(span);
      statusEl.textContent = "Request failed.";
    } finally {
      setBusy(false);
    }
  }

  tempEl.addEventListener("input", () => { tempValue.textContent = Number(tempEl.value).toFixed(2); });

  document.querySelectorAll('input[name="mode"]').forEach((radio) => radio.addEventListener("change", syncMode));
  document.querySelectorAll(".chip").forEach((chip) => chip.addEventListener("click", () => {
    const modeInput = document.querySelector('input[name="mode"][value="' + chip.dataset.mode + '"]');
    modeInput.checked = true;
    syncMode();
    promptEl.value = chip.dataset.text;
    promptEl.focus();
  }));
  goEl.addEventListener("click", run);
  promptEl.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      run();
    }
  });
  syncMode();
})();
</script>
</body>
</html>
"""


def build_handler(checkpoint: dict):
    model = checkpoint["model"]
    tokenizer = checkpoint["tokenizer"]
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        server_version = "PrimDemo/0.1"

        def log_message(self, fmt: str, *args) -> None:
            # Keep the console quiet during normal use; errors still show below.
            if args and str(args[1]).startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: dict) -> None:
            self._send(status, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self) -> None:  # noqa: N802 (name required by BaseHTTPRequestHandler)
            if self.path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/api/health":
                self._send_json(HTTPStatus.OK, {"ok": True, "vocab_size": tokenizer.vocab_size})
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/api/generate":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "request body is missing or too large"})
                return
            try:
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(data, dict):
                    raise ValueError("request must be a JSON object")
                text = data.get("text")
                mode = data.get("mode", "ask")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("prompt text is required")
                if len(text) > 1200:
                    raise ValueError("prompt text is too long (maximum 1200 characters)")
                if mode not in ("ask", "raw"):
                    raise ValueError("mode must be 'ask' or 'raw'")

                temperature = float(data.get("temperature", 0.8))
                top_k = int(data.get("top_k", 40))
                max_new_tokens = int(data.get("max_new_tokens", 100))
                seed = int(data.get("seed", np.random.default_rng().integers(0, 2**31 - 1)))
                if not np.isfinite(temperature) or not (0.0 <= temperature <= 3.0):
                    raise ValueError("temperature must be between 0 and 3")
                if not (0 <= top_k <= 10000):
                    raise ValueError("top_k must be between 0 and 10000")
                if not (1 <= max_new_tokens <= 240):
                    raise ValueError("max_new_tokens must be between 1 and 240")
                if not (0 <= seed < 2**31):
                    raise ValueError("seed is outside the accepted range")
            except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc) or "invalid JSON"})
                return

            prompt = f"Q: {text.strip()}\nA:" if mode == "ask" else text
            try:
                with lock:
                    completion = generate(
                        model,
                        tokenizer,
                        prompt,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        stop="\n\n",
                        rng=np.random.default_rng(seed),
                    )
            except Exception as exc:  # keep the server alive if one request fails
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"generation failed: {exc}"})
                return
            self._send_json(HTTPStatus.OK, {"completion": completion, "seed": seed})

    return Handler


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local Prim web demo.")
    parser.add_argument("--checkpoint", default="checkpoints/prim_small.npz")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        checkpoint = load_checkpoint(args.checkpoint)
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"error: could not load checkpoint {args.checkpoint!r}: {exc}\n"
            "Train one first with: python train.py"
        )
    try:
        server = ThreadingHTTPServer((args.host, args.port), build_handler(checkpoint))
    except OSError as exc:
        raise SystemExit(f"error: could not start server on {args.host}:{args.port}: {exc}")
    shown_host = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"Prim demo is running at http://{shown_host}:{args.port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
