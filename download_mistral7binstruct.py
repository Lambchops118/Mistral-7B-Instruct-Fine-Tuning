from pathlib import Path

from huggingface_hub import snapshot_download


REPO_ID = "mistralai/Mistral-7B-Instruct-v0.3"
MODEL_DIR = Path.home() / "mistral_models" / "7B-Instruct-v0.3"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

snapshot_download(
    repo_id=REPO_ID,
    local_dir=MODEL_DIR,
    allow_patterns=[
        "*.json",
        "*.safetensors",
        "tokenizer.model*",
    ],
)

# Older downloads may only contain the original consolidated checkpoint.
# Keep a compatibility rename for that case only. If the Hugging Face sharded
# checkpoint exists, do not create a conflicting model.safetensors file.
consolidated_path = MODEL_DIR / "consolidated.safetensors"
model_path = MODEL_DIR / "model.safetensors"
sharded_index_path = MODEL_DIR / "model.safetensors.index.json"

if (
    consolidated_path.exists()
    and not model_path.exists()
    and not sharded_index_path.exists()
):
    consolidated_path.rename(model_path)

