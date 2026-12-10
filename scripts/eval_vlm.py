"""Score one VLM on every image of sets.csv, answer locked to the 1,000 ImageNet class names.

Usage: eval_vlm.py DATA OUT MODEL_ID [--sets design,testA,testC] [--limit N] [--tag NAME]
Writes OUT/<tag>.jsonl (appends; skips images already scored, so a restart resumes).
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
from pathlib import Path

from parse import answer_for
from PIL import Image
from vllm import LLM, SamplingParams

PROMPT = (
    "Here is the list of the 1,000 ImageNet classes, one per line:\n{classes}\n\n"
    "Which class from the list best describes the main subject of the image? "
    "Answer with the class name exactly as written in the list."
)


def locked_params(names: list[str], max_tokens: int = 32, keep_markers: bool = False) -> SamplingParams:
    """Greedy, answer locked to the names. keep_markers keeps the reasoning markers so parse_answer can split them."""
    common = {"temperature": 0, "max_tokens": max_tokens, "skip_special_tokens": not keep_markers}
    try:  # vLLM >= 0.11
        from vllm.sampling_params import StructuredOutputsParams

        return SamplingParams(**common, structured_outputs=StructuredOutputsParams(choice=names))
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams

        return SamplingParams(**common, guided_decoding=GuidedDecodingParams(choice=names))


def data_url(path: Path) -> str:
    """Re-encode without EXIF; no file name ever reaches the model."""
    img = Image.open(path).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("model")
    ap.add_argument("--sets", default="design,testA,testC")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=256)
    # Models that always reason first (Inkling's card: minimum effort "does not fully disable reasoning"):
    # the parser makes vLLM apply the name lock only after the reasoning block closes.
    ap.add_argument("--reasoning-parser", default="")
    ap.add_argument("--reasoning-effort", type=float, default=None)
    ap.add_argument("--reasoning-parser-plugin", default="", help="file registering a custom reasoning parser")
    ap.add_argument("--max-tokens", type=int, default=32)
    # Thinking-on run (2026-12-10): enable_thinking=True (Gemma 4; Qwen4 maps it to its default effort "high"),
    # answer read after the model's own end-of-reasoning marker (parse.FORMATS), images limited to --paths.
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--fmt", default=None, choices=[None, "qwen4", "gemma4"])
    ap.add_argument("--paths", type=Path, default=None, help="file of image paths, one per line")
    a = ap.parse_args()

    names = json.loads((a.data / "classnames.json").read_text())
    index = {n: i for i, n in enumerate(names)}
    rows = [r for r in csv.DictReader((a.data / "sets.csv").read_text().splitlines()) if r["set"] in a.sets.split(",")]
    if a.paths:
        keep = set(a.paths.read_text().split("\n")) - {""}
        rows = [r for r in rows if r["path"] in keep]
        assert len(rows) == len(keep), f"{len(keep)} paths listed, {len(rows)} found in the sets"
    if a.limit:
        rows = rows[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    dest = a.out / f"{a.tag or a.model.split('/')[-1]}.jsonl"
    done = {json.loads(l)["path"] for l in dest.open()} if dest.exists() else set()
    rows = [r for r in rows if r["path"] not in done]
    print(f"{len(done)} already scored, {len(rows)} to go")
    if not rows:
        return

    if a.reasoning_parser_plugin:  # vLLM checks the parser name in this process before the engine loads the plugin
        from vllm.reasoning import ReasoningParserManager

        ReasoningParserManager.import_reasoning_parser(a.reasoning_parser_plugin)
    llm = LLM(model=a.model, max_model_len=a.max_model_len, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 1},
              # Qwen4's card: its tokenizer/processor needs trust_remote_code=True; official Qwen repo only (Julien, 2026-12-09).
              trust_remote_code=a.model.startswith("Qwen/"),
              **({"reasoning_parser": a.reasoning_parser} if a.reasoning_parser else {}),
              **({"reasoning_parser_plugin": a.reasoning_parser_plugin} if a.reasoning_parser_plugin else {}))
    reasoning = bool(a.reasoning_parser)
    params = locked_params(names, a.max_tokens, keep_markers=reasoning)
    kwargs = {"enable_thinking": a.thinking}
    if a.reasoning_effort is not None:
        kwargs["reasoning_effort"] = a.reasoning_effort
    text = PROMPT.format(classes="\n".join(names))
    for s in range(0, len(rows), a.batch):
        chunk = rows[s : s + a.batch]
        convs = [[{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": data_url(a.data / r["path"])}},
        ]}] for r in chunk]
        outs = llm.chat(convs, params, use_tqdm=False, chat_template_kwargs=kwargs)
        with dest.open("a") as fh:
            for r, o in zip(chunk, outs):
                out = o.outputs[0]
                ans, how = answer_for(out.text, names, a.fmt) if reasoning else (out.text.strip(), "")
                rec = {"path": r["path"], "set": r["set"], "label": int(r["label"]),
                       "answer": ans, "pred": index.get(ans, -1)}
                if reasoning:
                    rec |= {"match": how, "out_tokens": len(out.token_ids), "finish": out.finish_reason,
                            "raw": out.text}
                fh.write(json.dumps(rec) + "\n")
        print(f"{s + len(chunk)}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
