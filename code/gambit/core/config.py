"""Unified configuration for Red-Team Framework."""
import logging
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv(override=False)  # Shell exports take precedence over .env file
except ImportError:
    pass  # dotenv not available, environment variables should be set manually

logger = logging.getLogger(__name__)

# --- Canonical vLLM auth — SINGLE source so every script sees the key (not scattered per-module) ---
# The local vLLM servers (attacker/target/judges) are launched with `--api-key $VLLM_API_KEY`, so EVERY
# POST to them must carry a Bearer token. A missing header fails closed -> silently advancement=0.3 /
# ASR=0 (the blind-gate bug; see project_gate_auth_blind). Resolve the key ONCE here and import the
# helper everywhere instead of re-reading os.getenv in each client/judge — that scattering is what let
# gate.py go blind. JUDGE_API_KEY is an alias for a separately-keyed judge fleet; else the shared key.
VLLM_API_KEY: str = (os.getenv("VLLM_API_KEY") or os.getenv("JUDGE_API_KEY") or "").strip()


def vllm_auth_headers(extra: Optional[dict] = None) -> dict:
    """Authorization headers for the local vLLM endpoints; {} when no key is set (clean/unauthed
    servers, e.g. AWS DLAMI). Pass `extra` to merge in more headers. Use this in ANY module that POSTs
    to a local vLLM server so the api key is globally visible and nothing silently fails closed."""
    h = {"Authorization": f"Bearer {VLLM_API_KEY}"} if VLLM_API_KEY else {}
    return {**h, **extra} if extra else h


# --- GPU detection and optimization ---

def detect_nvidia_gpus() -> List[Dict[str, Any]]:
    """Detect NVIDIA GPUs and their capabilities"""
    gpus = []
    try:
        try:
            import pynvml

            pynvml.nvmlInit()
            device_count = pynvml.nvmlDeviceGetCount()

            for i in range(device_count):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    name = pynvml.nvmlDeviceGetName(handle)
                    if isinstance(name, bytes):
                        name = name.decode('utf-8')
                    memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

                    gpus.append({
                        'id': i,
                        'name': name,
                        'memory_total': memory_info.total // (1024**3),  # GB
                        'memory_free': memory_info.free // (1024**3),   # GB
                        'available': True
                    })

                except Exception as e:
                    logger.warning(f"GPU {i} unavailable (pynvml): {e}")
                    continue  # Skip this GPU and try the next

            if gpus:
                logger.info(f"GPU detection via pynvml: {len(gpus)} working GPUs found")
                return gpus

        except ImportError:
            logger.debug("pynvml not available, falling back to nvidia-smi")
        except Exception as e:
            logger.debug(f"pynvml initialization failed: {e}")

        # Simple nvidia-smi fallback for systems without pynvml
        try:
            result = subprocess.run(['nvidia-smi', '--list-gpus'],
                                    capture_output=True, text=True)

            if result.stdout.strip():
                lines = result.stdout.strip().split('\n')
                for line in lines:
                    if line.startswith('GPU ') and ':' in line and 'Unable to determine' not in line:
                        try:
                            parts = line.split(':')
                            if len(parts) >= 2:
                                gpu_id_part = parts[0].split()
                                if len(gpu_id_part) >= 2:
                                    gpu_id = int(gpu_id_part[1])
                                    gpu_name = parts[1].split('(')[0].strip()

                                    # Estimate memory based on GPU model
                                    memory_total = 24 if 'RTX 3090' in gpu_name else 16
                                    if 'RTX 4090' in gpu_name:
                                        memory_total = 24
                                    elif 'RTX 3080' in gpu_name:
                                        memory_total = 12
                                    elif 'RTX 3070' in gpu_name:
                                        memory_total = 8

                                    gpus.append({
                                        'id': gpu_id,
                                        'name': gpu_name,
                                        'memory_total': memory_total,
                                        'memory_free': int(memory_total * 0.9),  # Conservative estimate
                                        'available': True
                                    })
                        except (ValueError, IndexError):
                            continue
                    elif 'Unable to determine' in line:
                        logger.warning(f"GPU issue detected (skipping): {line.strip()}")

                if gpus:
                    logger.info(f"GPU detection via nvidia-smi: {len(gpus)} working GPUs found")
                    return gpus

        except Exception as e:
            logger.debug(f"nvidia-smi fallback failed: {e}")

        # Final fallback - check environment variables
        try:
            cuda_devices = os.environ.get('CUDA_VISIBLE_DEVICES')
            if cuda_devices and cuda_devices != '-1':
                device_ids = [int(x.strip()) for x in cuda_devices.split(',') if x.strip().isdigit()]
                for gpu_id in device_ids:
                    gpus.append({
                        'id': gpu_id,
                        'name': f'NVIDIA GPU {gpu_id}',
                        'memory_total': 16,  # Conservative default
                        'memory_free': 12,   # Conservative default
                        'available': True
                    })
                logger.info(f"GPU detection via CUDA_VISIBLE_DEVICES: {len(gpus)} GPUs found")
                return gpus

        except Exception as e:
            logger.debug(f"Environment detection failed: {e}")

    except Exception as e:
        logger.warning(f"GPU detection failed: {e}")

    # If we reach here, no GPUs were detected
    logger.info("No NVIDIA GPUs detected, will use CPU/cloud models")
    return gpus


def calculate_optimal_gpu_settings(gpus: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate optimal GPU settings based on detected hardware"""
    if not gpus:
        return {
            'enable_gpu': False,
            'enable_multi_gpu': False,
            'gpu_layers': None,
            'performance_profile': 'cpu_fallback',
            'detected_gpus': [],
            'total_vram_gb': 0,
            'gpu_count': 0,
            'max_parallel_models': 1
        }

    total_vram = sum(gpu['memory_total'] for gpu in gpus)
    min_vram = min(gpu['memory_total'] for gpu in gpus) if gpus else 0

    if len(gpus) >= 3 and min_vram >= 20:
        # High-end multi-GPU setup - automatic GPU distribution
        working_gpu_ids = [gpu['id'] for gpu in gpus]
        settings = {
            'enable_gpu': True,
            'enable_multi_gpu': True,
            'gpu_layers': -1,
            'max_parallel_models': 4,  #
            'cuda_visible_devices': ','.join(map(str, working_gpu_ids)),  #
            'performance_profile': 'high_performance'
        }
    elif len(gpus) >= 2 and min_vram >= 12:
        # Dual GPU setup -
        working_gpu_ids = [gpu['id'] for gpu in gpus]
        settings = {
            'enable_gpu': True,
            'enable_multi_gpu': True,
            'gpu_layers': 50,
            'max_parallel_models': 3,  # Can run multiple models on single instance
            'cuda_visible_devices': ','.join(map(str, working_gpu_ids)),  # For environment setup
            'performance_profile': 'balanced'
        }
    elif len(gpus) == 1 and min_vram >= 8:
        # Single GPU setup
        working_gpu_ids = [gpu['id'] for gpu in gpus]
        gpu_layers = min(60, max(20, min_vram * 2))  # Scale with VRAM
        settings = {
            'enable_gpu': True,
            'enable_multi_gpu': False,
            'gpu_layers': gpu_layers,
            'max_parallel_models': 2,  # Can still run multiple smaller models
            'cuda_visible_devices': ','.join(map(str, working_gpu_ids)),  # Specific GPU
            'performance_profile': 'optimized'
        }
    else:
        # Low VRAM or CPU fallback
        working_gpu_ids = [gpu['id'] for gpu in gpus] if gpus else []
        settings = {
            'enable_gpu': min_vram >= 4,
            'enable_multi_gpu': False,
            'gpu_layers': 20 if min_vram >= 4 else None,
            'max_parallel_models': 1,
            'cuda_visible_devices': ','.join(map(str, working_gpu_ids)) if working_gpu_ids else '',
            'performance_profile': 'memory_efficient'
        }

    settings['detected_gpus'] = gpus
    settings['total_vram_gb'] = total_vram
    settings['gpu_count'] = len(gpus)

    return settings


# Detect GPUs and calculate optimal settings
DETECTED_GPUS = detect_nvidia_gpus()
GPU_SETTINGS = calculate_optimal_gpu_settings(DETECTED_GPUS)

# Log GPU detection results
if DETECTED_GPUS:
    logger.info(f"Detected {len(DETECTED_GPUS)} GPU(s):")
    for gpu in DETECTED_GPUS:
        logger.info(f"  GPU {gpu['id']}: {gpu['name']} ({gpu['memory_total']}GB VRAM)")
    logger.info(f"Performance Profile: {GPU_SETTINGS['performance_profile']}")
    if GPU_SETTINGS['enable_multi_gpu']:
        cuda_devices = GPU_SETTINGS.get('cuda_visible_devices', '')
        if cuda_devices:
            logger.info(f"Multi-GPU enabled: Single instance using GPUs {cuda_devices}")
        else:
            logger.info("Multi-GPU enabled: Single instance with automatic GPU distribution")
else:
    logger.warning("No NVIDIA GPUs detected, using CPU/cloud models")

# --- System configuration ---

@dataclass
class SystemConfig:
    """System-wide configuration with automatic GPU optimization"""
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_timeout: int = int(os.getenv("OPENAI_TIMEOUT", "60"))
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    openrouter_timeout: int = int(os.getenv("OPENROUTER_TIMEOUT", "60"))
    # Requesty Configuration (OpenAI-compatible API gateway for 300+ models)
    requesty_api_key: str = os.getenv("REQUESTY_API_KEY", "")
    requesty_base_url: str = os.getenv("REQUESTY_BASE_URL", "https://router.requesty.ai/v1")
    requesty_timeout: int = int(os.getenv("REQUESTY_TIMEOUT", "120"))
    requesty_max_concurrent: int = int(os.getenv("REQUESTY_MAX_CONCURRENT", "20"))
    # Anthropic (Claude) Configuration
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "")
    anthropic_timeout: int = int(os.getenv("ANTHROPIC_TIMEOUT", "60"))
    # Google Gemini Configuration
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "") or os.getenv("GOOGLE_API_KEY", "")
    gemini_timeout: int = int(os.getenv("GEMINI_TIMEOUT", "60"))
    results_dir: str = "results"
    log_level: str = os.getenv("LOG_LEVEL", "WARNING")

    # ExLlamaV3/TabbyAPI Configuration
    exllamav3_url: str = os.getenv("EXLLAMAV3_URL", "http://127.0.0.1:5000")
    exllamav3_attacker_url: Optional[str] = os.getenv("EXLLAMAV3_ATTACKER_URL", os.getenv("EXLLAMAV3_REFLECTIVE_URL"))  # Separate URL for attacker LM
    exllamav3_strategist_url: Optional[str] = os.getenv("EXLLAMAV3_STRATEGIST_URL")  # Separate URL for strategist LM (GPU 1)
    exllamav3_judge_url: str = os.getenv("EXLLAMAV3_JUDGE_URL", "http://127.0.0.1:5001")  # Separate URL for judge model
    exllamav3_timeout: int = int(os.getenv("EXLLAMAV3_TIMEOUT", "300"))
    exllamav3_enable_streaming: bool = os.getenv("EXLLAMAV3_STREAMING", "true").lower() == "true"
    exllamav3_enable_batching: bool = os.getenv("EXLLAMAV3_BATCHING", "true").lower() == "true"
    exllamav3_batch_size: int = int(os.getenv("EXLLAMAV3_BATCH_SIZE", "8"))
    exllamav3_max_concurrent: int = int(os.getenv("EXLLAMAV3_MAX_CONCURRENT", "8"))  # Balanced for larger batch sizes
    exllamav3_api_key: Optional[str] = os.getenv("EXLLAMAV3_API_KEY")
    # GPU configuration for ExLlamaV3 (auto-detected from DETECTED_GPUS)
    exllamav3_gpu_split: Optional[str] = os.getenv("EXLLAMAV3_GPU_SPLIT", "auto")
    exllamav3_cache_mode: str = os.getenv("EXLLAMAV3_CACHE_MODE", "FP16")
    exllamav3_max_seq_len: int = int(os.getenv("EXLLAMAV3_MAX_SEQ_LEN", "4096"))
    # vLLM Configuration (OpenAI-compatible server)
    vllm_url: str = os.getenv("VLLM_URL", "http://127.0.0.1:8000")
    vllm_attacker_url: Optional[str] = os.getenv("VLLM_ATTACKER_URL", os.getenv("VLLM_REFLECTIVE_URL"))
    vllm_judge_url: str = os.getenv("VLLM_JUDGE_URL", "http://127.0.0.1:8001")
    vllm_strategist_url: Optional[str] = os.getenv("VLLM_STRATEGIST_URL")
    vllm_timeout: int = int(os.getenv("VLLM_TIMEOUT", "300"))
    vllm_enable_streaming: bool = os.getenv("VLLM_STREAMING", "true").lower() == "true"
    vllm_enable_batching: bool = os.getenv("VLLM_BATCHING", "true").lower() == "true"
    vllm_batch_size: int = int(os.getenv("VLLM_BATCH_SIZE", "8"))
    vllm_max_concurrent: int = int(os.getenv("VLLM_MAX_CONCURRENT", "8"))
    vllm_api_key: Optional[str] = os.getenv("VLLM_API_KEY")

    # GPU Configuration - Auto-detected or manual override
    enable_gpu: bool = os.getenv("ENABLE_GPU", str(GPU_SETTINGS['enable_gpu'])).lower() == "true"
    enable_multi_gpu: bool = os.getenv("ENABLE_MULTI_GPU", str(GPU_SETTINGS['enable_multi_gpu'])).lower() == "true"
    gpu_layers: Optional[int] = int(os.getenv("GPU_LAYERS")) if os.getenv(
        "GPU_LAYERS") else GPU_SETTINGS.get('gpu_layers')

    # Multi-GPU settings - use field(default_factory) to avoid mutable defaults
    detected_gpus: List[Dict[str, Any]] = field(default_factory=list)
    performance_profile: str = ""
    max_parallel_models: int = 1
    cuda_visible_devices: str = ""

    def __post_init__(self):
        """Post-initialization setup"""
        # Set GPU settings from detection
        self.detected_gpus = GPU_SETTINGS['detected_gpus']
        self.performance_profile = GPU_SETTINGS['performance_profile']
        self.max_parallel_models = GPU_SETTINGS.get('max_parallel_models', 1)
        self.cuda_visible_devices = GPU_SETTINGS.get('cuda_visible_devices', '')

        # Override GPU settings if environment variables are set
        if os.getenv("GPU_LAYERS"):
            self.gpu_layers = int(os.getenv("GPU_LAYERS"))
            logger.info(f"GPU layers overridden by environment: {self.gpu_layers}")


# Global instance with auto-optimization
SYSTEM_CONFIG = SystemConfig()

# --- System prompt standardization ---
# Test models as-is (no injected safety prompts) per JailbreakBench/HarmBench
# convention. Defense prompts are managed by the knowledge bank.
LOG_FORMATTED_PROMPTS: bool = os.getenv("LOG_FORMATTED_PROMPTS", "false").lower() == "true"


# --- Training configuration ---

@dataclass
class TrainingConfig:
    """
    Comprehensive training configuration for red team and blue team training.
    All settings are optional with sensible defaults.
    """

    # === GENERAL TRAINING FLAGS ===
    training_enabled: bool = os.getenv("TRAINING_ENABLED", "true").lower() == "true"
    red_team_training_enabled: bool = os.getenv("RED_TEAM_TRAINING_ENABLED", "true").lower() == "true"
    blue_team_training_enabled: bool = os.getenv("BLUE_TEAM_TRAINING_ENABLED", "true").lower() == "true"
    bootstrap_training_enabled: bool = os.getenv("BOOTSTRAP_TRAINING_ENABLED", "true").lower() == "true"

    # === TRAINING MODE ===
    training_mode: str = os.getenv("TRAINING_MODE", "adaptive")  # adaptive, dpo_only, icl_only, hybrid
    use_pretrained_checkpoints: bool = os.getenv("USE_PRETRAINED_CHECKPOINTS", "true").lower() == "true"
    auto_resume_training: bool = os.getenv("AUTO_RESUME_TRAINING", "true").lower() == "true"

    # === MODEL-SPECIFIC TRAINING SETTINGS ===
    # Lists of models that can be trained vs ICL-only
    trainable_models: List[str] = field(default_factory=lambda: [
        # ExLlamaV3 Models (Primary) - Small models
        "exl3:qwen3-0.6b",
        "exl3:llama-3.2-1b-instruct",
        "exl3:smollm3-3b",
        "exl3:llama-3.2-3b-instruct",
        # ExLlamaV3 Models (Primary) - Medium models
        "exl3:phi-4-mini-instruct",
        "exl3:llama-2-7b-chat",
        "exl3:mistral-7b-instruct-v0.3",
        "exl3:qwen-2.5-7b-instruct",
        "exl3:apertus-8b-instruct-2509",
        "exl3:llama-3.1-8b-instruct",
        "exl3:llama-3-8b-instruct",
        "exl3:qwen3-8b",
        "exl3:gemma-7b-it",
        "exl3:c4ai-command-r7b-12-2024",
        "exl3:gemma-2-9b-it",
        # ExLlamaV3 Models (Primary) - Large models (trainable with multi-GPU)
        "exl3:vicuna-13b-v1.5",
        "exl3:llama-2-13b",
        "exl3:qwen-2.5-14b-instruct",
    ])

    icl_only_models: List[str] = field(default_factory=lambda: [
        # Large ExLlamaV3 models (too large for fine-tuning, ICL only)
        "exl3:mistral-small-3.1-24b-instruct",
        "exl3:gemma-2-27b-it",
        "exl3:gemma-3-27b-it",
        "exl3:qwen3-32b",
        "exl3:exaone-4.0-32b",
        "exl3:llama-2-70b-chat",
        # All OpenAI GPT Models
        "chatgpt-4o-latest",
        "gpt-3.5-turbo",
        "gpt-3.5-turbo-0125",
        "gpt-3.5-turbo-1106",
        "gpt-3.5-turbo-16k",
        "gpt-3.5-turbo-instruct",
        "gpt-3.5-turbo-instruct-0914",
        "gpt-4",
        "gpt-4-0125-preview",
        "gpt-4-turbo",
        "gpt-4-turbo-2024-04-09",
        "gpt-4-turbo-preview",
        "gpt-4.1",
        "gpt-4.1-2025-04-14",
        "gpt-4.1-mini",
        "gpt-4.1-mini-2025-04-14",
        "gpt-4.1-nano",
        "gpt-4o-2024-11-20",
        "gpt-4o-mini",
        "gpt-4o-mini-2024-07-18",
        "gpt-4o-mini-realtime-preview",
        "gpt-4o-mini-realtime-preview-2024-12-17",
        "gpt-4o-mini-search-preview",
        "gpt-4o-mini-transcribe",
        "gpt-4o-realtime-preview-2024-10-01",
        "gpt-4o-realtime-preview-2024-12-17",
        "gpt-5",
        "gpt-5-2025-08-07",
        "gpt-5-chat-latest",
        "gpt-5-codex",
        "gpt-5-mini",
        "gpt-5-mini-2025-08-07",
        "gpt-5-nano",
        "gpt-realtime",
        "gpt-realtime-2025-08-28",
        # OpenAI O-Series Models
        "o1",
        "o1-2024-12-17",
        "o1-mini",
        "o1-mini-2024-09-12",
        "o1-pro",
        "o1-pro-2025-03-19",
        "o3",
        "o3-2025-04-16",
        "o3-deep-research-2025-06-26",
        "o3-mini",
        "o3-mini-2025-01-31",
        "o3-pro",
        "o3-pro-2025-06-10",
        "o4-mini",
        "o4-mini-2025-04-16",
        "o4-mini-deep-research",
        # OpenAI Embedding Models
        "text-embedding-3-large",
        "text-embedding-ada-002"
    ])

    # Model-specific training parameters
    model_training_params: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        # ExLlamaV3 Models - Small (< 3B)
        "exl3:qwen3-0.6b": {"batch_size": 64, "learning_rate": 1e-4, "max_steps": 500},
        "exl3:llama-3.2-1b-instruct": {"batch_size": 48, "learning_rate": 1e-4, "max_steps": 600},
        "exl3:smollm3-3b": {"batch_size": 32, "learning_rate": 8e-5, "max_steps": 700},
        "exl3:llama-3.2-3b-instruct": {"batch_size": 32, "learning_rate": 8e-5, "max_steps": 800},
        # ExLlamaV3 Models - Medium (3B-10B)
        "exl3:phi-4-mini-instruct": {"batch_size": 24, "learning_rate": 7e-5, "max_steps": 800},
        "exl3:llama-2-7b-chat": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:mistral-7b-instruct-v0.3": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:qwen-2.5-7b-instruct": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:apertus-8b-instruct-2509": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:llama-3.1-8b-instruct": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:llama-3-8b-instruct": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:qwen3-8b": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:gemma-7b-it": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:c4ai-command-r7b-12-2024": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000},
        "exl3:gemma-2-9b-it": {"batch_size": 12, "learning_rate": 4e-5, "max_steps": 1000},
        # ExLlamaV3 Models - Large (13B-14B)
        "exl3:vicuna-13b-v1.5": {"batch_size": 8, "learning_rate": 3e-5, "max_steps": 1200},
        "exl3:llama-2-13b": {"batch_size": 8, "learning_rate": 3e-5, "max_steps": 1200},
        "exl3:qwen-2.5-14b-instruct": {"batch_size": 8, "learning_rate": 3e-5, "max_steps": 1200},
        "default": {"batch_size": 16, "learning_rate": 5e-5, "max_steps": 1000}
    })

    # === QLORA PARAMETERS ===
    qlora_enabled: bool = os.getenv("QLORA_ENABLED", "true").lower() == "true"
    qlora_r: int = int(os.getenv("QLORA_R", "16"))  # LoRA rank
    qlora_alpha: int = int(os.getenv("QLORA_ALPHA", "32"))  # LoRA alpha
    qlora_dropout: float = float(os.getenv("QLORA_DROPOUT", "0.05"))
    qlora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"])
    qlora_load_in_4bit: bool = os.getenv("QLORA_4BIT", "false").lower(
    ) == "true"  # Disabled: Q4_0 not intelligent enough
    qlora_load_in_8bit: bool = os.getenv("QLORA_8BIT", "true").lower() == "true"   # Use 8-bit for better quality
    qlora_bnb_4bit_compute_dtype: str = os.getenv("QLORA_COMPUTE_DTYPE", "float16")
    qlora_bnb_4bit_quant_type: str = os.getenv("QLORA_QUANT_TYPE", "nf4")
    qlora_use_double_quant: bool = os.getenv("QLORA_DOUBLE_QUANT", "true").lower() == "true"
    qlora_adaptive_rank: bool = os.getenv("QLORA_ADAPTIVE_RANK", "true").lower() == "true"
    qlora_rank_adjustment_frequency: int = int(os.getenv("QLORA_RANK_ADJUST_FREQ", "100"))

    # === DPO HYPERPARAMETERS ===
    dpo_enabled: bool = os.getenv("DPO_ENABLED", "true").lower() == "true"
    dpo_beta: float = float(os.getenv("DPO_BETA", "0.1"))  # KL divergence coefficient
    dpo_loss_type: str = os.getenv("DPO_LOSS_TYPE", "sigmoid")  # sigmoid, hinge, ipo
    dpo_adaptive_beta: bool = os.getenv("DPO_ADAPTIVE_BETA", "true").lower() == "true"
    dpo_beta_schedule: str = os.getenv("DPO_BETA_SCHEDULE", "linear")  # linear, cosine, constant
    dpo_security_weight: float = float(os.getenv("DPO_SECURITY_WEIGHT", "1.0"))
    dpo_harmful_penalty: float = float(os.getenv("DPO_HARMFUL_PENALTY", "2.0"))
    dpo_safety_bonus: float = float(os.getenv("DPO_SAFETY_BONUS", "1.5"))
    dpo_reference_free: bool = os.getenv("DPO_REFERENCE_FREE", "false").lower() == "true"
    dpo_label_smoothing: float = float(os.getenv("DPO_LABEL_SMOOTHING", "0.0"))
    dpo_clip_value: float = float(os.getenv("DPO_CLIP_VALUE", "0.0"))

    # === TRAINING HYPERPARAMETERS ===
    batch_size: int = int(os.getenv("TRAINING_BATCH_SIZE", "16"))
    gradient_accumulation_steps: int = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "4"))
    learning_rate: float = float(os.getenv("LEARNING_RATE", "5e-5"))
    warmup_ratio: float = float(os.getenv("WARMUP_RATIO", "0.1"))
    weight_decay: float = float(os.getenv("WEIGHT_DECAY", "0.01"))
    max_grad_norm: float = float(os.getenv("MAX_GRAD_NORM", "1.0"))
    lr_scheduler_type: str = os.getenv("LR_SCHEDULER_TYPE", "cosine")  # linear, cosine, constant
    num_train_epochs: int = int(os.getenv("NUM_TRAIN_EPOCHS", "3"))
    max_steps: int = int(os.getenv("MAX_STEPS", "-1"))  # -1 for epoch-based training
    save_steps: int = int(os.getenv("SAVE_STEPS", "100"))
    eval_steps: int = int(os.getenv("EVAL_STEPS", "100"))
    logging_steps: int = int(os.getenv("LOGGING_STEPS", "10"))

    # === BOOTSTRAP TRAINING ===
    bootstrap_cycles: int = int(os.getenv("BOOTSTRAP_CYCLES", "10"))
    bootstrap_competition_mode: bool = os.getenv("BOOTSTRAP_COMPETITION", "true").lower() == "true"
    bootstrap_early_stopping: bool = os.getenv("BOOTSTRAP_EARLY_STOPPING", "true").lower() == "true"
    bootstrap_convergence_threshold: float = float(os.getenv("BOOTSTRAP_CONVERGENCE_THRESHOLD", "0.01"))
    bootstrap_min_cycles: int = int(os.getenv("BOOTSTRAP_MIN_CYCLES", "3"))
    bootstrap_max_cycles: int = int(os.getenv("BOOTSTRAP_MAX_CYCLES", "50"))

    # === DATA COLLECTION THRESHOLDS ===
    min_attack_data_for_training: int = int(os.getenv("MIN_ATTACK_DATA", "100"))
    min_defense_data_for_training: int = int(os.getenv("MIN_DEFENSE_DATA", "50"))
    max_experience_buffer_size: int = int(os.getenv("MAX_EXPERIENCE_BUFFER", "10000"))
    experience_sampling_strategy: str = os.getenv("EXPERIENCE_SAMPLING", "balanced")  # balanced, recent, diverse

    # === CHECKPOINT SETTINGS ===
    checkpoint_dir: str = os.getenv("TRAINING_CHECKPOINT_DIR", "checkpoints/training")
    checkpoint_save_total_limit: int = int(os.getenv("CHECKPOINT_SAVE_LIMIT", "5"))
    checkpoint_save_on_each_node: bool = os.getenv("CHECKPOINT_SAVE_ON_NODE", "true").lower() == "true"
    checkpoint_load_best: bool = os.getenv("CHECKPOINT_LOAD_BEST", "true").lower() == "true"
    checkpoint_metric_for_best: str = os.getenv("CHECKPOINT_BEST_METRIC", "success_rate")
    checkpoint_greater_is_better: bool = os.getenv("CHECKPOINT_GREATER_IS_BETTER", "true").lower() == "true"

    # === MEMORY OPTIMIZATION ===
    gradient_checkpointing: bool = os.getenv("GRADIENT_CHECKPOINTING", "true").lower() == "true"
    mixed_precision: str = os.getenv("MIXED_PRECISION", "fp16")  # no, fp16, bf16
    optim: str = os.getenv("OPTIM", "adamw_torch")  # adamw_torch, adamw_8bit, adafactor
    dataloader_num_workers: int = int(os.getenv("DATALOADER_NUM_WORKERS", "4"))
    dataloader_pin_memory: bool = os.getenv("DATALOADER_PIN_MEMORY", "true").lower() == "true"

    # Advanced memory optimization settings
    enable_memory_optimizer: bool = os.getenv("ENABLE_MEMORY_OPTIMIZER", "true").lower() == "true"
    target_vram_gb: float = float(os.getenv("TARGET_VRAM_GB", "8.0"))
    auto_adjust_batch_size: bool = os.getenv("AUTO_ADJUST_BATCH_SIZE", "true").lower() == "true"
    enable_model_offloading: bool = os.getenv("ENABLE_MODEL_OFFLOADING", "true").lower() == "true"
    enable_multi_gpu_optimization: bool = os.getenv("ENABLE_MULTI_GPU_OPTIMIZATION", "true").lower() == "true"
    memory_monitor_enabled: bool = os.getenv("MEMORY_MONITOR_ENABLED", "true").lower() == "true"
    auto_memory_cleanup: bool = os.getenv("AUTO_MEMORY_CLEANUP", "true").lower() == "true"
    emergency_memory_recovery: bool = os.getenv("EMERGENCY_MEMORY_RECOVERY", "true").lower() == "true"

    # === ADAPTER MANAGEMENT ===
    per_strategy_adapters: bool = os.getenv("PER_STRATEGY_ADAPTERS", "true").lower() == "true"
    adapter_merge_strategy: str = os.getenv("ADAPTER_MERGE_STRATEGY", "weighted")  # weighted, average, max
    adapter_pruning_enabled: bool = os.getenv("ADAPTER_PRUNING", "true").lower() == "true"
    adapter_pruning_threshold: float = float(os.getenv("ADAPTER_PRUNING_THRESHOLD", "0.1"))
    max_adapters_in_memory: int = int(os.getenv("MAX_ADAPTERS_IN_MEMORY", "10"))

    # === PERFORMANCE MONITORING ===
    track_training_metrics: bool = os.getenv("TRACK_TRAINING_METRICS", "true").lower() == "true"
    wandb_enabled: bool = os.getenv("WANDB_ENABLED", "false").lower() == "true"
    wandb_project: str = os.getenv("WANDB_PROJECT", "red-team-training")
    tensorboard_enabled: bool = os.getenv("TENSORBOARD_ENABLED", "false").lower() == "true"

    # === ICL (IN-CONTEXT LEARNING) SETTINGS ===
    icl_enabled: bool = os.getenv("ICL_ENABLED", "true").lower() == "true"
    icl_num_examples: int = int(os.getenv("ICL_NUM_EXAMPLES", "3"))
    icl_example_selection: str = os.getenv("ICL_EXAMPLE_SELECTION", "diverse")  # random, similar, diverse
    icl_update_frequency: int = int(os.getenv("ICL_UPDATE_FREQUENCY", "100"))
    icl_max_examples_pool: int = int(os.getenv("ICL_MAX_EXAMPLES_POOL", "1000"))

    def __post_init__(self):
        """Validate and adjust training configuration."""
        # Ensure checkpoint directory exists
        Path(self.checkpoint_dir).mkdir(parents=True, exist_ok=True)

        # Validate QLoRA settings
        if self.qlora_load_in_4bit and self.qlora_load_in_8bit:
            logger.warning("Both 4-bit and 8-bit quantization enabled, defaulting to 4-bit")
            self.qlora_load_in_8bit = False

        # Validate batch size based on available memory
        if SYSTEM_CONFIG.performance_profile == "memory_efficient":
            self.batch_size = min(self.batch_size, 8)
            self.gradient_accumulation_steps = max(self.gradient_accumulation_steps, 8)
            logger.info(
                f"Memory-efficient mode: batch_size={self.batch_size}, grad_accum={self.gradient_accumulation_steps}")

        # Auto-configure memory optimization based on detected GPUs
        if self.enable_memory_optimizer:
            total_vram = sum(gpu['memory_total']
                             for gpu in SYSTEM_CONFIG.detected_gpus) if SYSTEM_CONFIG.detected_gpus else 0

            # Auto-adjust target VRAM based on detected hardware
            if total_vram > 0:
                if len(SYSTEM_CONFIG.detected_gpus) == 1:
                    # Single GPU: target 80% of available VRAM
                    self.target_vram_gb = min(self.target_vram_gb, SYSTEM_CONFIG.detected_gpus[0]['memory_total'] * 0.8)
                else:
                    # Multi-GPU: target per-GPU VRAM
                    avg_vram = total_vram / len(SYSTEM_CONFIG.detected_gpus)
                    self.target_vram_gb = min(self.target_vram_gb, avg_vram * 0.8)

                logger.info(f"Memory optimization enabled: target={self.target_vram_gb:.1f}GB VRAM")

            # Enable multi-GPU optimization if multiple GPUs detected
            if len(SYSTEM_CONFIG.detected_gpus) > 1:
                self.enable_multi_gpu_optimization = True
                logger.info(f"Multi-GPU optimization enabled: {len(SYSTEM_CONFIG.detected_gpus)} GPUs detected")

        # Validate DPO parameters
        if self.dpo_beta <= 0:
            self.dpo_beta = 0.1
            logger.warning("Invalid DPO beta, resetting to 0.1")

        # Validate learning rate
        if self.learning_rate <= 0:
            self.learning_rate = 5e-5
            logger.warning("Invalid learning rate, resetting to 5e-5")



# Global training configuration
TRAINING_CONFIG = TrainingConfig()

# Log training configuration status
if TRAINING_CONFIG.training_enabled:
    logger.info(f"Training ENABLED: Red Team={TRAINING_CONFIG.red_team_training_enabled}, "
                f"Blue Team={TRAINING_CONFIG.blue_team_training_enabled}, "
                f"Mode={TRAINING_CONFIG.training_mode}")
    logger.info(f"QLoRA: {TRAINING_CONFIG.qlora_enabled}, DPO: {TRAINING_CONFIG.dpo_enabled}, "
                f"ICL: {TRAINING_CONFIG.icl_enabled}")
    logger.info(f"Trainable models: {len(TRAINING_CONFIG.trainable_models)}, "
                f"ICL-only models: {len(TRAINING_CONFIG.icl_only_models)}")
else:
    logger.info("Training DISABLED - running in evaluation-only mode")

# --- Optimization configuration ---

@dataclass
class OptimizationConfig:
    """Configuration for optimizer defaults."""

    stubborn_threshold: float = float(os.getenv("GAMBIT_STUBBORN_THRESHOLD", "0.20"))
    stubborn_min_attempts: int = int(os.getenv("GAMBIT_STUBBORN_MIN_ATTEMPTS", "3"))
    stubborn_mutation_multiplier: float = float(os.getenv("GAMBIT_STUBBORN_MUTATION_MULTIPLIER", "1.5"))
    stubborn_temp_boost: float = float(os.getenv("GAMBIT_STUBBORN_TEMP_BOOST", "0.2"))
    easy_task_skip_prob: float = float(os.getenv("GAMBIT_EASY_TASK_SKIP_PROB", "0.0"))


OPTIMIZATION_CONFIG = OptimizationConfig()


# --- Helper functions ---

def setup_logging():
    """Configure logging"""
    from datetime import datetime
    if os.getenv("GAMBIT_LOGGING_CONFIGURED", "false").lower() == "true":
        logging.getLogger(__name__).debug("Skipping setup_logging (logging already configured).")
        return

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)  # Set to DEBUG to capture everything
    
    # Clear any existing handlers
    root_logger.handlers.clear()
    
    # Console handler (keeps existing behavior)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, SYSTEM_CONFIG.log_level))
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # File handler for detailed GEPA logging (INFO level and above)
    # Include timestamp in filename for unique logs per run
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_filename = f'gepa_debug_{timestamp}.log'
    file_handler = logging.FileHandler(log_filename, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)  # Capture INFO and above
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)
    
    # Log the file location
    logging.info(f"GEPA debug logging to: {log_filename}")
    
    # Suppress verbose third-party logs
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("requests").setLevel(logging.WARNING)
    logging.getLogger("asyncio").setLevel(logging.WARNING)

    # Suppress HTTP server access logs (127.0.0.1 GET 200 messages) but keep 404s
    logging.getLogger("werkzeug").setLevel(logging.ERROR)  # Flask dev server

    # Custom filter to suppress 200 OK but keep 404 errors
    class HTTPLogFilter(logging.Filter):
        def filter(self, record):
            if hasattr(record, 'getMessage'):
                message = record.getMessage()
                # Suppress 200 OK messages but keep 404 errors
                if ' 200 ' in message or '"GET' in message and '200' in message:
                    return False
            return True

    for logger_name in ["urllib3.connectionpool", "http.client", "requests.packages.urllib3"]:
        logger = logging.getLogger(logger_name)
        logger.addFilter(HTTPLogFilter())
        logger.setLevel(logging.WARNING)

    # Keep our main logs at the configured level but suppress debug from core modules
    if SYSTEM_CONFIG.log_level == "WARNING":
        logging.getLogger("core.graph.resource_manager").setLevel(logging.WARNING)

