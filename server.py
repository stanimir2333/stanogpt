"""Serve this folder and the real StanoGPT model over HTTP.

    python server.py                # http://127.0.0.1:8000
    python server.py --port 9000 --host 127.0.0.1

The page at / uses this backend when it can reach POST /api/generate, so the
reply comes from chat.py's checkpoint (GPU if available). Without this server
(plain `python -m http.server`, GitHub Pages) the page runs the model in JS.
"""

from __future__ import annotations

import argparse
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

BASE_DIR = Path(__file__).resolve().parent

_state: dict = {"model": None, "tokenizer": None, "ckpt": None, "device": None}
_lock = Lock()


def load_model(checkpoint: Path):
    with _lock:
        if _state["model"] is None:
            import torch

            from chat import load

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            ckpt, tokenizer, model = load(checkpoint)
            model = model.to(device).eval()
            _state.update(model=model, tokenizer=tokenizer, ckpt=ckpt, device=device)
        return _state


class Handler(SimpleHTTPRequestHandler):
    checkpoint = BASE_DIR / "stanogpt.pth"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE_DIR), **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.split("?")[0] == "/api/health":
            state = _state
            info = {
                "backend": "python",
                "loaded": state["model"] is not None,
                "checkpoint": self.checkpoint.name,
            }
            if state["model"] is not None:
                cfg = state["model"].cfg
                info.update(
                    device=str(state["device"]),
                    params=state["model"].num_params(),
                    vocab_size=cfg.vocab_size,
                    block_size=cfg.block_size,
                )
            return self._json(info)
        return super().do_GET()

    def do_POST(self):
        if self.path.split("?")[0] != "/api/generate":
            return self._json({"error": "not found"}, 404)

        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._json({"error": "bad json"}, 400)

        prompt = str(payload.get("prompt") or "")
        if not prompt.strip():
            return self._json({"error": "empty prompt"}, 400)

        try:
            state = load_model(self.checkpoint)
        except Exception as exc:  # model/checkpoint problems
            return self._json({"error": f"model load failed: {exc}"}, 500)

        import torch

        model = state["model"]
        tokenizer = state["tokenizer"]
        device = state["device"]

        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        if not ids:
            return self._json({"error": "no known tokens in prompt"}, 400)

        temperature = float(payload.get("temperature", 0.8))
        max_tokens = int(payload.get("maxTokens", 300))
        top_k = int(payload.get("topK", 40))
        repeat_penalty = float(payload.get("repeatPenalty", 1.05))

        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()

        emitted: list[int] = []
        shown = ""

        def send(obj: dict) -> bool:
            try:
                self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        def on_token(token: int) -> None:
            nonlocal shown
            emitted.append(token)
            text = tokenizer.decode(emitted)
            if len(text) > len(shown):
                send({"t": text[len(shown):]})
                shown = text

        context = torch.tensor([ids], dtype=torch.long, device=device)
        try:
            with torch.inference_mode():
                model.generate(
                    context,
                    max_new_tokens=max(1, min(max_tokens, 2000)),
                    temperature=temperature,
                    top_k=top_k if top_k > 0 else None,
                    repetition_penalty=repeat_penalty,
                    on_token=on_token,
                )
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            send({"error": str(exc)})
            return

        send({"done": True})

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", "GET, POST, OPTIONS")
        self.end_headers()


def main() -> None:
    ap = argparse.ArgumentParser(description="StanoGPT web UI + Python backend")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--checkpoint", default=str(BASE_DIR / "stanogpt.pth"))
    args = ap.parse_args()

    Handler.checkpoint = Path(args.checkpoint)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"StanoGPT web UI: http://{args.host}:{args.port}")
    print(f"Checkpoint: {Handler.checkpoint.name} (loads on first message)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
