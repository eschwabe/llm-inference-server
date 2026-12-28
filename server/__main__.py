"""Start the server. Run: python -m server"""

import argparse

import torch
import uvicorn
from tokenizers import Tokenizer

from core.model import Config, Qwen3
from core.scheduler import ContinuousScheduler, SerialScheduler, StaticScheduler
from server.app import create_app
from server.engine import Engine
from server.weights import REPO, load_config, load_end_tokens, load_weights, model_dir

SCHEDULERS = {
    "serial": SerialScheduler,
    "static": StaticScheduler,
    "continuous": ContinuousScheduler,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Qwen3-0.6B.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--scheduler", default="continuous", choices=SCHEDULERS)
    parser.add_argument("--max-length", type=int, default=4608, help="prompt plus output tokens")
    parser.add_argument("--batch", type=int, default=16, help="most requests to run at once")
    args = parser.parse_args()

    path = model_dir()
    weights = load_weights(path, getattr(torch, args.dtype), args.device)
    model = Qwen3(Config.from_dict(load_config(path)), weights)
    engine = Engine(SCHEDULERS[args.scheduler](model, args.max_length, args.batch))
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    app = create_app(engine, tokenizer, REPO, load_end_tokens(path))
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
