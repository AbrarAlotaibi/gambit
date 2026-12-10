import os
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER","0")
from huggingface_hub import snapshot_download
p = snapshot_download(
    "RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16",
    local_dir=os.path.join(os.environ.get("MODELS_DIR","/hdd/cluster-user/vllm_models"),"Mistral-Small-3.1-24B-Instruct-2503-w4a16"),
    allow_patterns=["*.safetensors","*.json","*.model","tekken*","tokenizer*","*.txt"])
print("DOWNLOADED:", p)
