import os
from huggingface_hub import snapshot_download

os.makedirs("/users/souldammar/stage_llm/stage_llm/models/camembertav2-base", exist_ok=True)

snapshot_download(
    repo_id="almanach/camembertav2-base",
    local_dir="/users/souldammar/stage_llm/stage_llm/models/camembertav2-base",
    )
print("Model downloaded successfully.")