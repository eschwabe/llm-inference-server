"""Download Qwen3-0.6B and check that its weights load. Run: python -m scripts.download_model"""

from server.weights import load_weights, model_dir

if __name__ == "__main__":
    path = model_dir(download=True)
    weights = load_weights(path)
    values = sum(t.numel() for t in weights.values())
    print(f"{path}\n{len(weights)} tensors, {values:,} values")
