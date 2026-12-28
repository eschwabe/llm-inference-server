"""Start the server. Run: python -m server"""

import argparse

import torch
import uvicorn
from tokenizers import Tokenizer

from core.cache import PagedCache
from core.scheduler import ContinuousScheduler, SerialScheduler, StaticScheduler
from server.app import create_app
from server.engine import Engine
from server.weights import REPO, best_device, load_end_tokens, load_model, model_dir

SCHEDULERS = {
    "serial": SerialScheduler,
    "static": StaticScheduler,
    "continuous": ContinuousScheduler,
}


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Qwen3-0.6B.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default=best_device())
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--scheduler", default="continuous", choices=SCHEDULERS)
    parser.add_argument("--max-length", type=positive, default=2048, help="prompt plus output")
    # `continuous` reserves batch * max-length * 112 KiB at the start: 3.8 GB with these defaults.
    parser.add_argument("--batch", type=positive, default=16, help="most requests to run at once")
    parser.add_argument(
        "--chunk", type=positive, help="most prompt tokens per step (continuous only; default: all)"
    )
    parser.add_argument(
        "--paged-tokens",
        type=positive,
        help="share one cache of this many tokens, in pages, instead of a fixed slot per request",
    )
    parser.add_argument(
        "--share-prefixes",
        action="store_true",
        help="reuse the cache of prompts that start the same way (needs --paged-tokens)",
    )
    args = parser.parse_args()
    if args.scheduler != "continuous" and (args.chunk or args.paged_tokens):
        parser.error("--chunk and --paged-tokens need --scheduler continuous")
    if args.share_prefixes and not args.paged_tokens:
        parser.error("--share-prefixes needs --paged-tokens")

    path = model_dir()
    model = load_model(path, getattr(torch, args.dtype), args.device)
    options = {}
    if args.scheduler == "continuous":
        paged = (
            PagedCache(model, args.paged_tokens, args.share_prefixes) if args.paged_tokens else None
        )
        options = {"chunk": args.chunk, "cache": paged}
    engine = Engine(SCHEDULERS[args.scheduler](model, args.max_length, args.batch, **options))
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    app = create_app(engine, tokenizer, REPO, load_end_tokens(path))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
