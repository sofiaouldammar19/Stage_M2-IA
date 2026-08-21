import os
from huggingface_hub import snapshot_download

os.makedirs("chemin_model", exist_ok=True)

snapshot_download(
    repo_id="almanach/camembertav2-base",
    local_dir="chemin_model",
    )
print("Model downloaded successfully.")