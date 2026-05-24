import os
import json
import time
import random
import re
import hashlib
from typing import Any, Dict, List, Optional, Tuple
from http import HTTPStatus

import dashscope
from dashscope import MultiModalConversation

SCHEMA_VERSION = "scene_challenge_profiler_v11"

# ============================================================
# V11 Student Training Philosophy
# ============================================================
# AUTHORITATIVE STUDENT TRAINING FORMATS:
#   1. student_train_structured_v12.jsonl (PRIMARY)
#      - Compact, schema-first, semantically typed
#      - Fields: clean_scene, active_challenges, active_pls,
#                primary_pls, secondary_pls, export_tuples,
#                confidence, abstain
#      - Student learns structured boundary signals
#
#   2. student_train_reasoning_light_v12.jsonl (AUXILIARY)
#      - One short rationale per sample
#      - No long scene summaries or teacher narrative
#
# ============================================================

# ============================================================
# Config
# ============================================================
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY", "").strip()
if DASHSCOPE_API_KEY:
    dashscope.api_key = DASHSCOPE_API_KEY

# ============================================================
# v11: Model Configuration
# ============================================================
# Qwen VL Model Selection:
#   - qwen-vl-max-latest: Latest flagship model (recommended for production)
#   - qwen-vl-max: Stable flagship model
#   - qwen-vl-plus: Balanced performance/cost
#   - qwen3-vl-plus: Previous generation
# For pilot batch, use the latest and most capable model
VLM_MODEL = os.getenv("QWEN_VL_MODEL", "qwen-vl-max-latest").strip()
IMAGE_URL = os.getenv(
    "IMAGE_URL",
    "https://data-hit-lyu.oss-cn-beijing.aliyuncs.com/CODA%E6%9E%81%E7%AB%AF%E6%83%85%E5%86%B5/0088.jpg",
).strip()
IMAGE_FILE = os.getenv("IMAGE_FILE", "").strip()
OUTPUT_DIR = os.getenv("OUTPUT_DIR", ".").strip()
NUM_TRIALS = int(os.getenv("NUM_TRIALS", "3"))  # Reduced from 5 to 3 for faster processing
ENABLE_W1_MULTI_TRIAL = os.getenv("ENABLE_W1_MULTI_TRIAL", "0").strip().lower() in ("1", "true", "yes")

ENABLE_W1_LIGHT_CONSENSUS = os.getenv("ENABLE_W1_LIGHT_CONSENSUS", "1").strip().lower() in ("1", "true", "yes")
W1_LIGHT_TRIALS = int(os.getenv("W1_LIGHT_TRIALS", "3"))
TEACHER_CORE_PHRASE_FLOOR = float(os.getenv("TEACHER_CORE_PHRASE_FLOOR", "0.60"))
# Minimum average challenge_confidence across trials to keep a challenge in core list.
# Challenges below this threshold are evidence-weak and likely fabricated for clean scenes.
CHALLENGE_CONFIDENCE_CORE_MIN = float(os.getenv("CHALLENGE_CONFIDENCE_CORE_MIN", "0.45"))
# V13: 阈值配置改为从文件加载（专家标注后更新）
# 临时保留旧阈值用于向后兼容
PL_SUPPORT_CLEAN_SCENE_THRESHOLD = float(os.getenv("PL_SUPPORT_CLEAN_SCENE_THRESHOLD", "0.40"))

# V13新增: 加载专家标注的阈值配置
def load_thresholds_v13(config_path: str = '.claude/thresholds_v13.json') -> Dict[str, Dict[str, float]]:
    """加载V13阈值配置（专家标注后更新）"""
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    # 默认阈值（临时使用，需要专家标注后替换）
    return {
        'challenge_evidence': {'low': 0.25, 'medium': 0.40, 'high': 0.70},
        'semantic': {'low': 0.60, 'medium': 0.80, 'high': 0.90},
        'w1_severity': {'low': 0.40, 'medium': 0.65, 'high': 0.85},
        'challenge_priority': {'low': 0.30, 'medium': 0.50, 'high': 0.75},
        'visual_citation': {'low': 0.70, 'medium': 0.85, 'high': 0.95}
    }

THRESHOLDS_V13 = load_thresholds_v13()
STATUS_TO_SOFT: Dict[str, float] = {
    "confirmed": 1.0,
    "probable": 0.75,
    "possible": 0.50,
    "weak": 0.30,
}
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
RETRY_BASE_SLEEP = float(os.getenv("RETRY_BASE_SLEEP", "1.0"))
JSON_REPAIR_MAX_CHARS = int(os.getenv("JSON_REPAIR_MAX_CHARS", "12000"))
ENABLE_LLM_JSON_REPAIR = os.getenv("ENABLE_LLM_JSON_REPAIR", "1").strip().lower() in ("1", "true", "yes")
SEED = os.getenv("SEED", "").strip()

TEMPERATURE_W1 = float(os.getenv("TEMPERATURE_W1", "0.10"))
TOP_P_W1 = float(os.getenv("TOP_P_W1", "0.90"))
MAX_TOKENS_W1 = int(os.getenv("MAX_TOKENS_W1", "4096"))

TEMPERATURE_PL = float(os.getenv("TEMPERATURE_PL", "0.10"))
TOP_P_PL = float(os.getenv("TOP_P_PL", "0.90"))
MAX_TOKENS_PL = int(os.getenv("MAX_TOKENS_PL", "2048"))


MAX_TOKENS_REPAIR = int(os.getenv("MAX_TOKENS_REPAIR", "2048"))

# ============================================================
# v11: Runtime Mode Switches
# ============================================================
# Strict Paper Mode: 绂佹鎵€鏈?fallback/recovery/auto-promotion
# 璁烘枃涓诲疄楠屽敮涓€鍏佽妯″紡
STRICT_PAPER_MODE = os.getenv("STRICT_PAPER_MODE", "1").strip().lower() in ("1", "true", "yes")

# Dev Recovery Mode: 淇濈暀 heuristic/repair/fallback锛岃緭鍑哄啓鍏ュ崟鐙棩蹇?

# Human Anchor Mode and Planner Interface removed in v12 (unused)

# Semantic verifier thresholds
SEMANTIC_ACTIVATION_MIN = float(os.getenv("SEMANTIC_ACTIVATION_MIN", "0.60"))
SEMANTIC_MECHANISM_MIN = float(os.getenv("SEMANTIC_MECHANISM_MIN", "0.55"))
SEMANTIC_BELIEF_MIN = float(os.getenv("SEMANTIC_BELIEF_MIN", "0.60"))
SEMANTIC_CONFLICT_MAX = float(os.getenv("SEMANTIC_CONFLICT_MAX", "0.35"))
SEMANTIC_IGNORANCE_MAX = float(os.getenv("SEMANTIC_IGNORANCE_MAX", "0.45"))
MIN_VISUAL_CITATIONS = int(os.getenv("MIN_VISUAL_CITATIONS", "2"))
MAX_VISUAL_CITATIONS = int(os.getenv("MAX_VISUAL_CITATIONS", "6"))
SEMANTIC_JUDGE_ENABLED = os.getenv("SEMANTIC_JUDGE_ENABLED", "1").strip().lower() in ("1", "true", "yes")
MAX_TOKENS_SEMANTIC_JUDGE = int(os.getenv("MAX_TOKENS_SEMANTIC_JUDGE", "1024"))
SEMANTIC_VERIFIER_NOTE = (
    "Strict-mode retention uses a judge-backed semantic verifier with forward/reverse "
    "premise checking; deterministic rule checks remain as pre-check and debug support."
)
UNCERTAINTY_FORMULATION_NOTE = (
    "Evidence-inspired conflict/ignorance-aware calibration; "
    "not a full Dempster-Shafer implementation."
)

# ============================================================
# V13新增: 离散化和阈值模块 (修改1)
# ============================================================

def discretize_score_adaptive(score: float, thresholds: Dict[str, float]) -> str:
    """
    将连续分数离散化为categorical levels

    Args:
        score: 连续分数 [0, 1]
        thresholds: {'low': 0.33, 'medium': 0.67, 'high': 0.90}

    Returns:
        'very_low' | 'low' | 'medium' | 'high'

    参考: Measuring Uncertainty Calibration (arXiv:2512.13872)
    """
    if score >= thresholds.get('high', 0.90):
        return 'high'
    elif score >= thresholds.get('medium', 0.67):
        return 'medium'
    elif score >= thresholds.get('low', 0.33):
        return 'low'
    else:
        return 'very_low'

# ============================================================
# Taxonomy
# ============================================================
REGION_SECTORS = [
    "front_left", "front_center", "front_right",
    "left_adjacent_lane", "right_adjacent_lane",
    "left_roadside", "right_roadside", "far_ahead"
]

PL_DEFS: Dict[str, str] = {
    "PL_lane_boundary_perception_limitation": "Potential limitation in perceiving reliable lane-boundary cues.",
    "PL_drivable_area_boundary_limitation": "Potential limitation in perceiving reliable drivable-area boundaries.",
    "PL_vru_observability_limitation": "Potential limitation in visually observing or isolating vulnerable road users.",
    "PL_traffic_control_recognition_limitation": "Potential limitation in recognizing or interpreting traffic-control cues.",
    "PL_object_existence_or_identity_limitation": "Potential limitation in deciding whether an object exists and what it is.",
    "PL_lane_topology_inference_limitation": "Potential limitation in inferring the intended lane/topology structure.",
    "PL_free_space_occupancy_limitation": "Potential limitation in judging whether drivable/free space is occupied or interfered with.",
}

MECHANISM_TAGS = [
    "haze_visibility",
    "glare_backlight",
    "low_light",
    "partial_occlusion",
    "low_contrast",
    "lane_cue_weakness",
    "roadside_screening",
    "topology_complexity",
    "open_set_artifact",
]

TARGET_TAGS = [
    "lane_boundary",
    "drivable_boundary",
    "vru",
    "traffic_control",
    "object_identity",
    "topology",
    "free_space",
]

SCOPE_TAGS = [
    "front_left",
    "front_center",
    "front_right",
    "left_adjacent_lane",
    "right_adjacent_lane",
    "left_roadside",
    "right_roadside",
    "far_ahead",
    "global_scene",
]

IMMEDIACY_BANDS = [
    "ego_proximal",
    "near_forward",
    "roadside_near",
    "mid_range",
    "far_ahead",
    "global_scene",
]

OPERATIONAL_QUESTION_TYPES = [
    "boundary",
    "occupancy",
    "recognition",
    "existence_identity",
    "topology",
    "observability",
]

OQS_FOCAL_ENTITY_CLASSES = [
    "lane_cue",
    "drivable_corridor_marker",
    "cone_barrier_workzone",
    "traffic_control",
    "vehicle",
    "vru",
    "open_set_obstacle",
    "context_display_or_background",
]

OQS_DRIVING_RELEVANCE_LEVELS = [
    "critical",
    "supportive",
    "context_only",
]

OQS_LOCALITY_LEVELS = [
    "near_forward",
    "adjacent_lane",
    "roadside_near",
    "far_ahead",
    "global_scene",
]

PL_TARGET_TO_ALLOWED: Dict[str, Dict[str, List[str]]] = {
    "PL_lane_boundary_perception_limitation": {
        "target_tags": ["lane_boundary"],
        "mechanism_tags": ["haze_visibility", "glare_backlight", "low_light", "lane_cue_weakness", "low_contrast", "partial_occlusion"],
    },
    "PL_drivable_area_boundary_limitation": {
        "target_tags": ["drivable_boundary"],
        "mechanism_tags": ["haze_visibility", "low_light", "low_contrast", "roadside_screening", "partial_occlusion", "topology_complexity"],
    },
    "PL_vru_observability_limitation": {
        "target_tags": ["vru"],
        "mechanism_tags": ["haze_visibility", "low_light", "glare_backlight", "partial_occlusion", "low_contrast", "roadside_screening"],
    },
    "PL_traffic_control_recognition_limitation": {
        "target_tags": ["traffic_control"],
        "mechanism_tags": ["haze_visibility", "low_light", "glare_backlight", "low_contrast", "partial_occlusion"],
    },
    "PL_object_existence_or_identity_limitation": {
        "target_tags": ["object_identity", "vru", "traffic_control"],
        "mechanism_tags": ["haze_visibility", "low_light", "glare_backlight", "partial_occlusion", "low_contrast", "open_set_artifact"],
    },
    "PL_lane_topology_inference_limitation": {
        "target_tags": ["topology"],
        "mechanism_tags": ["topology_complexity", "lane_cue_weakness", "haze_visibility", "low_light"],
    },
    "PL_free_space_occupancy_limitation": {
        "target_tags": ["free_space", "drivable_boundary"],
        "mechanism_tags": ["open_set_artifact", "partial_occlusion", "low_contrast", "haze_visibility"],
    },
}

MECH_TO_DEGRADATION: Dict[str, str] = {
    'haze_visibility': 'haze',
    'glare_backlight': 'glare',
    'low_light': 'low_light',
    'partial_occlusion': 'occlusion',
    'low_contrast': 'low_contrast',
    'lane_cue_weakness': 'low_contrast',
    'topology_complexity': 'haze',
    'roadside_screening': 'occlusion',
    'open_set_artifact': 'compression',
}

DEGRADATION_TO_MECHS: Dict[str, List[str]] = {
    'haze': ['haze_visibility', 'topology_complexity'],
    'glare': ['glare_backlight'],
    'low_light': ['low_light'],
    'occlusion': ['partial_occlusion', 'roadside_screening'],
    'low_contrast': ['low_contrast', 'lane_cue_weakness'],
    'compression': ['open_set_artifact'],
}

TARGET_TAG_KEYWORDS: Dict[str, List[str]] = {
    'lane_boundary': ['lane', 'marking', 'road edge', 'edge line'],
    'drivable_boundary': ['road edge', 'curb', 'boundary', 'drivable'],
    'vru': ['pedestrian', 'cyclist', 'motorcyclist', 'person', 'vru'],
    'traffic_control': ['traffic light', 'traffic sign', 'signal', 'signage'],
    'object_identity': ['vehicle', 'object', 'car', 'truck', 'bus', 'obstacle'],
    'topology': ['intersection', 'junction', 'merge', 'split', 'topology'],
    'free_space': ['free space', 'occupancy', 'clear path', 'open lane'],
}

# ============================================================
# v10 constants
# ============================================================
CHALLENGE_TYPES = [
    "lane_cue_visibility",
    "object_detail_washout",
    "traffic_control_discernibility",
    "vru_low_detail_observability",
    "free_space_ambiguity",
    "drivable_boundary_ambiguity",
    "topology_cue_ambiguity",
]

CHALLENGE_TYPE_TO_PL: Dict[str, List[Tuple[str, str]]] = {
    "lane_cue_visibility": [
        ("PL_lane_boundary_perception_limitation", "primary_candidate"),
        ("PL_lane_topology_inference_limitation", "secondary_candidate"),
    ],
    "object_detail_washout": [
        ("PL_object_existence_or_identity_limitation", "primary_candidate"),
        ("PL_traffic_control_recognition_limitation", "secondary_candidate"),
    ],
    "traffic_control_discernibility": [
        ("PL_traffic_control_recognition_limitation", "primary_candidate"),
        ("PL_object_existence_or_identity_limitation", "secondary_candidate"),
    ],
    "vru_low_detail_observability": [
        ("PL_vru_observability_limitation", "primary_candidate"),
        ("PL_object_existence_or_identity_limitation", "secondary_candidate"),
    ],
    "free_space_ambiguity": [
        ("PL_free_space_occupancy_limitation", "primary_candidate"),
        ("PL_drivable_area_boundary_limitation", "secondary_candidate"),
    ],
    "drivable_boundary_ambiguity": [
        ("PL_drivable_area_boundary_limitation", "primary_candidate"),
        ("PL_free_space_occupancy_limitation", "secondary_candidate"),
    ],
    "topology_cue_ambiguity": [
        ("PL_lane_topology_inference_limitation", "primary_candidate"),
        ("PL_lane_boundary_perception_limitation", "secondary_candidate"),
    ],
}

# V13新增: TC挑战到W1降质的因果映射
CHALLENGE_TO_W1_CAUSAL_MAP: Dict[str, List[Tuple[str, str]]] = {
    "lane_cue_visibility": [
        ("low_light", "primary"),  # 低光照导致车道线不可见
        ("low_contrast", "primary"),  # 低对比度导致车道线模糊
        ("lane_cue_weakness", "primary"),  # 车道线弱化（从low_contrast派生）
        ("haze_visibility", "secondary"),  # 雾霾降低能见度
        ("partial_occlusion", "secondary"),  # 部分遮挡
    ],
    "drivable_boundary_ambiguity": [
        ("low_light", "primary"),  # 低光照导致边界不清
        ("glare", "primary"),  # 眩光干扰边界识别
        ("low_contrast", "primary"),  # 低对比度导致边界模糊
        ("partial_occlusion", "secondary"),  # 部分遮挡
        ("roadside_screening", "secondary"),  # 路边遮挡
    ],
    "topology_cue_ambiguity": [
        ("haze", "primary"),  # 雾霾导致拓扑结构模糊
        ("haze_visibility", "primary"),  # 能见度降低（从haze派生）
        ("topology_complexity", "primary"),  # 拓扑复杂度增加（从haze派生）
        ("low_contrast", "secondary"),  # 低对比度
        ("low_light", "secondary"),  # 低光照
    ],
    "traffic_control_discernibility": [
        ("low_light", "primary"),  # 低光照导致交通标志不清
        ("glare", "primary"),  # 眩光干扰标志识别
        ("glare_backlight", "primary"),  # 背光眩光（从glare派生）
        ("haze_visibility", "secondary"),  # 雾霾降低能见度
        ("partial_occlusion", "secondary"),  # 部分遮挡
    ],
    "object_detail_washout": [
        ("haze", "primary"),  # 雾霾导致物体细节丢失
        ("low_light", "primary"),  # 低光照导致细节不清
        ("glare_backlight", "primary"),  # 背光眩光
        ("low_contrast", "secondary"),  # 低对比度
    ],
    "vru_low_detail_observability": [
        ("haze_visibility", "primary"),  # 能见度降低导致VRU不清
        ("low_contrast", "primary"),  # 低对比度
        ("partial_occlusion", "primary"),  # 部分遮挡
        ("roadside_screening", "primary"),  # 路边遮挡
        ("low_light", "secondary"),  # 低光照
        ("glare_backlight", "secondary"),  # 背光眩光
    ],
    "free_space_ambiguity": [
        ("low_contrast", "primary"),  # 低对比度导致自由空间不清
        ("partial_occlusion", "primary"),  # 部分遮挡
        ("roadside_screening", "primary"),  # 路边遮挡
        ("haze_visibility", "secondary"),  # 能见度降低
        ("low_light", "secondary"),  # 低光照
    ],
}

PL_SLOT_PRIORS: Dict[str, Dict[str, List[str]]] = {
    "PL_lane_boundary_perception_limitation": {
        "primary_target_tags": ["lane_boundary"],
        "secondary_target_tags": [],
        "primary_mechanism_tags": ["low_light", "low_contrast", "lane_cue_weakness"],
        "secondary_mechanism_tags": ["haze_visibility", "glare_backlight", "partial_occlusion"],
        "preferred_scope_tags": ["front_center", "front_left", "front_right"],
        "preferred_immediacy_bands": ["near_forward"],
    },
    "PL_drivable_area_boundary_limitation": {
        "primary_target_tags": ["drivable_boundary"],
        "secondary_target_tags": ["free_space"],
        "primary_mechanism_tags": ["low_contrast", "partial_occlusion", "roadside_screening"],
        "secondary_mechanism_tags": ["low_light", "haze_visibility", "topology_complexity"],
        "preferred_scope_tags": ["front_right", "front_center", "right_adjacent_lane"],
        "preferred_immediacy_bands": ["near_forward", "roadside_near"],
    },
    "PL_vru_observability_limitation": {
        "primary_target_tags": ["vru"],
        "secondary_target_tags": [],
        "primary_mechanism_tags": ["haze_visibility", "low_contrast", "partial_occlusion", "roadside_screening"],
        "secondary_mechanism_tags": ["low_light", "glare_backlight"],
        "preferred_scope_tags": ["right_roadside", "front_right"],
        "preferred_immediacy_bands": ["roadside_near", "near_forward"],
    },
    "PL_traffic_control_recognition_limitation": {
        "primary_target_tags": ["traffic_control"],
        "secondary_target_tags": [],
        "primary_mechanism_tags": ["glare_backlight", "low_contrast", "haze_visibility"],
        "secondary_mechanism_tags": ["low_light", "partial_occlusion"],
        "preferred_scope_tags": ["front_center", "far_ahead"],
        "preferred_immediacy_bands": ["near_forward", "far_ahead"],
    },
    "PL_object_existence_or_identity_limitation": {
        "primary_target_tags": ["object_identity"],
        "secondary_target_tags": ["vru", "traffic_control"],
        "primary_mechanism_tags": ["glare_backlight", "low_light"],
        "secondary_mechanism_tags": ["low_contrast", "haze_visibility", "partial_occlusion", "open_set_artifact"],
        "preferred_scope_tags": ["front_center", "front_left", "front_right"],
        "preferred_immediacy_bands": ["near_forward", "mid_range"],
    },
    "PL_lane_topology_inference_limitation": {
        "primary_target_tags": ["topology"],
        "secondary_target_tags": ["lane_boundary"],
        "primary_mechanism_tags": ["topology_complexity", "lane_cue_weakness"],
        "secondary_mechanism_tags": ["haze_visibility", "low_light"],
        "preferred_scope_tags": ["front_center", "far_ahead"],
        "preferred_immediacy_bands": ["near_forward", "far_ahead"],
    },
    "PL_free_space_occupancy_limitation": {
        "primary_target_tags": ["free_space"],
        "secondary_target_tags": ["drivable_boundary"],
        "primary_mechanism_tags": ["partial_occlusion"],
        "secondary_mechanism_tags": ["low_contrast", "haze_visibility", "open_set_artifact"],
        "preferred_scope_tags": ["right_adjacent_lane", "front_right", "front_center"],
        "preferred_immediacy_bands": ["near_forward", "ego_proximal"],
    },
}


# ============================================================
# v11: Dev Recovery Logging
# ============================================================
_VERIFICATION_REJECTION_LOG: List[Dict[str, Any]] = []

def _log_verifier_rejection(entry: Dict[str, Any]) -> None:
    entry = dict(entry)
    entry['timestamp'] = time.time()
    _VERIFICATION_REJECTION_LOG.append(entry)


# ============================================================
# Seed and utilities
# ============================================================
def _seed_to_int(seed_str: str) -> Optional[int]:
    if not seed_str:
        return None
    try:
        return int(seed_str)
    except Exception:
        h = hashlib.sha1(seed_str.encode("utf-8", errors="ignore")).hexdigest()[:8]
        return int(h, 16)


_SEED_INT = _seed_to_int(SEED)
_RNG = random.Random(_SEED_INT) if _SEED_INT is not None else random.Random()
if _SEED_INT is not None:
    random.seed(_SEED_INT)


def _sleep_backoff(attempt: int) -> None:
    time.sleep(RETRY_BASE_SLEEP * (2 ** attempt) + float(_RNG.random()) * 0.15)


def _stable_hash(text: str, n_hex: int = 10) -> str:
    return hashlib.sha1(text.encode("utf-8", errors="ignore")).hexdigest()[:n_hex]


def _stable_id(prefix: str, text: str, n_hex: int = 10) -> str:
    return f"{prefix}{_stable_hash(text, n_hex)}"


def _ensure_dir(path: str) -> None:
    os.makedirs(path or ".", exist_ok=True)


def safe_json_dump(path: str, obj: Any) -> None:
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def append_jsonl(path: str, record: Dict[str, Any]) -> None:
    """Append one JSON object as a line to JSONL file (true line-delimited JSON)"""
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, ensure_ascii=False) + '\n')


def write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    """Write multiple JSON objects as lines to JSONL file (true line-delimited JSON)"""
    _ensure_dir(os.path.dirname(path) or ".")
    with open(path, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


def _mm_content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, list):
        parts: List[str] = []
        for ele in content:
            if isinstance(ele, dict) and isinstance(ele.get("text"), str):
                parts.append(ele["text"])
        return "".join(parts)
    return str(content)


def _as_dict(x: Any) -> Dict[str, Any]:
    return x if isinstance(x, dict) else {}


def _as_list(x: Any) -> List[Any]:
    return x if isinstance(x, list) else []


def _clean_text(s: Any) -> str:
    if s is None:
        return ""
    return str(s).strip()


def _generate_stable_frame_id(image_url: str = '', image_file: str = '') -> str:
    """
    v11 P1-4: Generate stable frame_id from image URL or file path hash.
    Returns a short hash (first 12 chars of SHA256) for traceability.
    """
    source = image_url or image_file or IMAGE_URL or IMAGE_FILE
    if not source:
        # Fallback: timestamp-based ID
        return f"frame_{int(time.time() * 1000)}"

    # Generate SHA256 hash and take first 12 chars
    hash_obj = hashlib.sha256(source.encode('utf-8'))
    return f"frame_{hash_obj.hexdigest()[:12]}"


def _strip_code_fences(text: str) -> str:
    if not text:
        return ""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_fenced_json_candidates(text: str) -> List[str]:
    cands: List[str] = []
    if not isinstance(text, str) or not text.strip():
        return cands
    for pat in [r"```json\s*(.*?)```", r"```\s*(.*?)```"]:
        for m in re.finditer(pat, text, flags=re.S | re.I):
            body = m.group(1).strip()
            if body:
                cands.append(body)
    return cands


def _extract_first_json_object_balanced(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    t = _strip_code_fences(text)
    start = t.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i, ch in enumerate(t[start:], start=start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return t[start:i + 1]
    return None


def _basic_json_cleanup(s: str) -> str:
    s = s.strip()
    s = re.sub(r",\s*([}\]])", r"\1", s)
    return s


def _image_content_item() -> Dict[str, Any]:
    if IMAGE_URL:
        # v11 BUGFIX: Download image locally if URL download fails
        # Some VLM APIs have issues with certain URL formats or domains
        import urllib.request
        import tempfile
        import hashlib

        # Create cache directory
        cache_dir = os.path.join(OUTPUT_DIR, '.image_cache')
        os.makedirs(cache_dir, exist_ok=True)

        # Generate cache filename from URL hash
        url_hash = hashlib.md5(IMAGE_URL.encode()).hexdigest()[:12]
        cache_path = os.path.join(cache_dir, f'{url_hash}.jpg')

        # Download if not cached
        if not os.path.exists(cache_path):
            try:
                print(f'[IMAGE] Downloading {IMAGE_URL} to local cache...')
                urllib.request.urlretrieve(IMAGE_URL, cache_path)
                print(f'[IMAGE] Cached at {cache_path}')
            except Exception as e:
                print(f'[IMAGE] Download failed: {e}, trying direct URL...')
                return {"image": IMAGE_URL}

        # Use local file
        return {"image": f"file://{os.path.abspath(cache_path)}"}

    if IMAGE_FILE:
        return {"image": f"file://{os.path.abspath(IMAGE_FILE)}"}
    raise ValueError("Set IMAGE_URL or IMAGE_FILE")


def call_qwen_mm(
    messages: List[Dict[str, Any]],
    model: str = VLM_MODEL,
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: Optional[int] = 1200,
) -> str:
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            kwargs: Dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "result_format": "message",
            }
            if max_tokens is not None:
                kwargs["max_tokens"] = max_tokens
            resp = MultiModalConversation.call(**kwargs)
            if resp.status_code == HTTPStatus.OK:
                return _mm_content_to_text(resp.output["choices"][0]["message"]["content"])
            last_err = getattr(resp, "message", None) or str(resp)
            _sleep_backoff(attempt)
        except Exception as e:
            last_err = repr(e)
            _sleep_backoff(attempt)
    raise RuntimeError(f"DashScope call failed: {last_err}")


def _is_canonical_ref(ref: str) -> bool:
    return bool(re.match(r'^(ER|EO|EN)_[A-Za-z0-9]+$', _clean_text(ref)))


def _build_catalog_ref_lookup(catalog: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    for bucket in ('regions', 'objects', 'notes'):
        for rec in _as_list(catalog.get(bucket)):
            d = _as_dict(rec)
            ref = _clean_text(d.get('canonical_ref'))
            if ref:
                item = dict(d)
                item['_bucket'] = bucket
                lookup[ref] = item
    return lookup


def _collect_w1_degradation_types(scene_understanding: Dict[str, Any]) -> List[str]:
    observed: set = set()
    for reg in _as_list(_as_dict(scene_understanding).get('ego_centric_regions')):
        for dv in _as_list(_as_dict(reg).get('degradation_evidence')):
            t = _clean_text(_as_dict(dv).get('type'))
            if t:
                observed.add(t)
    for note in _as_list(_as_dict(scene_understanding).get('visual_evidence_notes')):
        blob = _clean_text(_as_dict(note).get('note')).lower()
        for deg_type in DEGRADATION_TO_MECHS:
            if deg_type.replace('_', ' ') in blob or deg_type in blob:
                observed.add(deg_type)
    expanded = set(observed)
    for deg_type in list(observed):
        for mech in DEGRADATION_TO_MECHS.get(deg_type, []):
            expanded.add(mech)
    return sorted(expanded)


# ============================================================
# V13新增: W1降质评估增强 (修改3)
# ============================================================

# W1降质严重性映射
W1_SEVERITY_SCORES = {
    'glare': 0.9,
    'glare_backlight': 0.9,
    'low_light': 0.8,
    'haze': 0.7,
    'haze_visibility': 0.7,
    'low_contrast': 0.6,
    'lane_cue_weakness': 0.5,
    'topology_complexity': 0.4,
}


def compute_w1_degradation_assessment(
    w1_items: List[Dict[str, Any]],
    degradation_types: List[str],
    thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    V13: 全面的W1降质评估（离散化）

    Returns:
        {
            'w1_any_degradation': bool,
            'w1_degradation_count': int,
            'w1_significant_degradation': bool,
            'w1_degradation_level': 'very_low' | 'low' | 'medium' | 'high',
            'w1_average_severity': float,
            'w1_degradation_types': List[str],
            'w1_evidence_quality': 'low' | 'medium' | 'high',
            'w1_interpretation': str,
            'w1_evidence_count': int,
            'w1_detailed_evidence_count': int
        }
    """
    # 基础检测（增强：两者任一非空）
    any_degradation = len(w1_items) > 0 or len(degradation_types) > 0
    degradation_count = len(degradation_types)

    # 严重性评估
    if degradation_types:
        avg_severity = _safe_mean([
            W1_SEVERITY_SCORES.get(dt, 0.5) for dt in degradation_types
        ])
    else:
        avg_severity = 0.0

    # 离散化严重性等级
    degradation_level = discretize_score_adaptive(avg_severity, thresholds)

    # 显著性判定（增强逻辑）
    significant_degradation = (
        degradation_count >= 3 or
        any(dt in ['glare', 'glare_backlight', 'low_light', 'occlusion']
            for dt in degradation_types) or
        degradation_level in ['high', 'medium'] or
        len(w1_items) >= 5  # 新增：证据数量也是显著性指标
    )

    # 证据质量评估（考虑文本描述）
    evidence_count = len(w1_items)
    has_detailed_cues = sum(1 for item in w1_items if len(item.get('cues', '')) > 20)

    if evidence_count >= 5 and has_detailed_cues >= 3:
        evidence_quality = 'high'
    elif evidence_count >= 3 and has_detailed_cues >= 2:
        evidence_quality = 'medium'
    else:
        evidence_quality = 'low'

    # 生成解释
    interpretation = _interpret_w1_degradation(
        any_degradation, significant_degradation,
        degradation_count, degradation_level
    )

    return {
        'w1_any_degradation': any_degradation,
        'w1_degradation_count': degradation_count,
        'w1_significant_degradation': significant_degradation,
        'w1_degradation_level': degradation_level,
        'w1_average_severity': round(avg_severity, 3),
        'w1_degradation_types': sorted(degradation_types),
        'w1_evidence_quality': evidence_quality,
        'w1_interpretation': interpretation,
        'w1_evidence_count': evidence_count,  # 新增
        'w1_detailed_evidence_count': has_detailed_cues,  # 新增

        # 向后兼容
        'w1_degradation_detected': any_degradation
    }


def _interpret_w1_degradation(
    any_deg: bool,
    significant: bool,
    count: int,
    level: str
) -> str:
    """生成W1降质解释"""
    if not any_deg:
        return "无降质检测"

    if significant:
        if level in ['high', 'medium']:
            return f"显著降质: {count}种类型，严重性{level}"
        else:
            return f"显著降质: {count}种类型（数量多）"
    else:
        return f"轻微降质: {count}种类型，严重性{level}"


def _build_region_content_map(catalog: Dict[str, Any], scene_understanding: Dict[str, Any]) -> Dict[str, bool]:
    region_content: Dict[str, bool] = {}
    for reg in _as_list(catalog.get('regions')):
        d = _as_dict(reg)
        sector = _clean_text(d.get('sector'))
        if sector:
            region_content[sector] = bool(_as_list(d.get('salient_cues')) or _as_list(d.get('top_degradation')))
    for reg in _as_list(_as_dict(scene_understanding).get('ego_centric_regions')):
        d = _as_dict(reg)
        sector = _clean_text(d.get('sector'))
        if sector and sector not in region_content:
            region_content[sector] = bool(d.get('region_has_content'))
    return region_content


def _ref_has_visual_content(rec: Dict[str, Any]) -> bool:
    bucket = _clean_text(_as_dict(rec).get('_bucket'))
    d = _as_dict(rec)
    if bucket == 'regions':
        return bool(_as_list(d.get('salient_cues')) or _as_list(d.get('top_degradation')))
    if bucket == 'objects':
        return bool(_clean_text(d.get('label')) or _clean_text(d.get('appearance')))
    if bucket == 'notes':
        return bool(_clean_text(d.get('note')))
    return False


def _target_keywords(target: str) -> List[str]:
    cleaned = _clean_text(target)
    if not cleaned:
        return []
    return TARGET_TAG_KEYWORDS.get(cleaned, [cleaned.replace('_', ' ')])


def _ref_blob_text(rec: Dict[str, Any]) -> str:
    d = dict(_as_dict(rec))
    d.pop('canonical_ref', None)
    return json.dumps(d, ensure_ascii=False, sort_keys=True).lower()


def _ref_matches_target(rec: Dict[str, Any], target: str) -> bool:
    keywords = [kw.lower() for kw in _target_keywords(target)]
    if not keywords:
        return False
    blob = _ref_blob_text(rec)
    return any(kw in blob for kw in keywords)


def _ref_matches_mechanisms(rec: Dict[str, Any], mechanisms: List[str]) -> bool:
    mech_terms = []
    for mech in mechanisms:
        mm = _clean_text(mech)
        if not mm:
            continue
        mech_terms.append(mm)
        mech_terms.append(MECH_TO_DEGRADATION.get(mm, mm))
        mech_terms.append(mm.replace('_', ' '))
        mech_terms.append(MECH_TO_DEGRADATION.get(mm, mm).replace('_', ' '))
    blob = _ref_blob_text(rec)
    return any(term and term in blob for term in mech_terms)


def _safe_mean(values: List[float]) -> float:
    return round(sum(values) / max(1, len(values)), 4) if values else 0.0


def parse_json_lenient(raw_text: str, stage_name: str = "unknown") -> Tuple[Optional[Dict[str, Any]], str, Dict[str, Any]]:
    debug: Dict[str, Any] = {
        "stage": stage_name,
        "failure_type": None,
        "raw_text": (raw_text or "")[:8000],
        "candidate_before_repair": None,
        "candidate_after_repair": None,
        "repair_used": False,
        "candidates_tried": 0,
    }
    text = raw_text or ""
    candidates: List[str] = []
    candidates.extend(_extract_fenced_json_candidates(text))
    bal = _extract_first_json_object_balanced(text)
    if bal:
        candidates.append(bal)
    stripped = _strip_code_fences(text)
    if stripped and stripped not in candidates:
        candidates.append(stripped)

    uniq: List[str] = []
    seen = set()
    for cand in candidates:
        cand = cand.strip()
        if cand and cand not in seen:
            seen.add(cand)
            uniq.append(cand)
    debug["candidates_tried"] = len(uniq)

    for cand in uniq:
        debug["candidate_before_repair"] = cand[:8000]
        try:
            return json.loads(_basic_json_cleanup(cand)), "", debug
        except Exception:
            continue

    repair_source = (uniq[0] if uniq else stripped).strip()
    if ENABLE_LLM_JSON_REPAIR and repair_source:
        prompt = (
            f"Repair the following {stage_name} response into one valid JSON object.\n"
            "Rules:\n"
            "- Preserve existing semantic content.\n"
            "- Do not invent information.\n"
            "- Fix formatting only.\n"
            "- Output JSON only.\n\n"
            + repair_source[:JSON_REPAIR_MAX_CHARS]
        )
        messages = [
            {"role": "system", "content": "Output one strict JSON object only."},
            {"role": "user", "content": [{"text": prompt}]},
        ]
        try:
            fixed = call_qwen_mm(messages, temperature=0.0, top_p=1.0, max_tokens=MAX_TOKENS_REPAIR)
            debug["repair_used"] = True
            repair_cands: List[str] = []
            repair_cands.extend(_extract_fenced_json_candidates(fixed))
            bal2 = _extract_first_json_object_balanced(fixed)
            if bal2:
                repair_cands.append(bal2)
            repair_cands.append(_strip_code_fences(fixed))
            for cand2 in repair_cands:
                cand2 = cand2.strip()
                if not cand2:
                    continue
                debug["candidate_after_repair"] = cand2[:8000]
                try:
                    return json.loads(_basic_json_cleanup(cand2)), "", debug
                except Exception:
                    continue
            debug["failure_type"] = "repair_failed"
            return None, "parse_json_lenient failed", debug
        except Exception:
            debug["failure_type"] = "repair_failed"
            return None, "parse_json_lenient failed", debug

    debug["failure_type"] = "no_json_found" if not uniq else "json_decode_failed"
    return None, "parse_json_lenient failed", debug


# ============================================================
# Prompts
# ============================================================
PL_KEYS_STR = "|".join(PL_DEFS.keys())
MECH_STR = "|".join(MECHANISM_TAGS)
TARGET_STR = "|".join(TARGET_TAGS)
SCOPE_STR = "|".join(SCOPE_TAGS)
IMMEDIACY_STR = "|".join(IMMEDIACY_BANDS)

W1_PROMPT = r'''
You are an expert in autonomous driving vision.

Given ONE driving IMAGE (single frame), produce a factual perception report.
Key principles:
- Only describe what is visually supported in this single frame.
- No future motion, no intent, no control advice, no risk claims.
- Visual degradation (glare, haze, low light, occlusion, weak markings, low contrast) is important evidence.
- Do NOT infer challenge phrases or perception limitations.
- Output JSON only.

Output JSON ONLY in this structure:
{
  "w1a": {
    "general_scene": "1-3 factual sentences",
    "sectors": [
      {
        "sector": "front_left|front_center|front_right|left_adjacent_lane|right_adjacent_lane|left_roadside|right_roadside|far_ahead",
        "clarity_level": "clear|degraded|ambiguous",
        "degradation_evidence": [
          {"type":"glare|blur|motion_blur|low_light|overexposure|underexposure|occlusion|weather|dirty_lens|compression|haze|low_contrast|sensor_noise|unknown",
           "severity":"low|medium|high",
           "cues":"short visible cues"}
        ],
        "salient_cues": ["..."],
        "coverage_note": "factual note"
      }
    ],
    "categories": {
      "lane_road": [{"sector":"...","label":"lane_marking|road_edge|drivable_area|intersection_marking|other","appearance":"...","clarity_level":"clear|degraded|ambiguous"}],
      "vehicles": [{"sector":"...","open_set_label":"car|truck|bus|motorcycle|unknown_vehicle|other","appearance":"...","clarity_level":"clear|degraded|ambiguous"}],
      "vrus": [{"sector":"...","open_set_label":"pedestrian|cyclist|motorcyclist|other_vru","appearance":"...","clarity_level":"clear|degraded|ambiguous"}],
      "traffic_controls": [{"sector":"...","open_set_label":"traffic_light|traffic_sign|crosswalk|arrow_marking|other_control","appearance":"...","clarity_level":"clear|degraded|ambiguous"}],
      "static_obstacles": [{"sector":"...","open_set_label":"barrier|cone|bollard|parked_object|debris|other_static","appearance":"...","clarity_level":"clear|degraded|ambiguous"}],
      "open_set_items": [{"sector":"...","open_set_label":"free text","appearance":"...","clarity_level":"clear|degraded|ambiguous","relevance_hint":"affects_visibility|affects_object_recognition|affects_drivable_area|context_only"}]
    }
  }
}
'''.strip()


# ---------------------------------------------------------------------------
# W1 normalization helpers (required by normalize_w1)
# ---------------------------------------------------------------------------
DEGR_TYPES = (
    "glare", "blur", "motion_blur", "low_light", "overexposure", "underexposure",
    "occlusion", "weather", "dirty_lens", "compression",
    "haze", "low_contrast", "sensor_noise", "unknown"
)

CLARITY_LEVELS = ("clear", "degraded", "ambiguous")


def _normalize_clarity(v):
    s = str(v).strip().lower() if v is not None else ""
    if s in CLARITY_LEVELS:
        return s
    if any(k in s for k in ["clear", "good", "high", "clean"]):
        return "clear"
    if any(k in s for k in ["degrad", "poor", "low", "bad", "obscur", "block", "limit"]):
        return "degraded"
    return "ambiguous"


def _normalize_severity(v):
    s = str(v).strip().lower() if v is not None else ""
    if s in ("low", "medium", "high", "critical"):
        return s
    if any(k in s for k in ["high", "sever", "strong", "extreme", "critical"]):
        return "high"
    if any(k in s for k in ["med", "moderate", "mid"]):
        return "medium"
    if any(k in s for k in ["low", "mild", "minor", "slight", "weak"]):
        return "low"
    return "medium"


def _normalize_degr_type(t, cues):
    t0 = str(t).strip().lower() if isinstance(t, str) else "unknown"
    c = (cues or "").lower()
    if t0 in DEGR_TYPES and t0 != "unknown":
        return t0
    if any(k in c for k in ["fog", "haze", "mist", "smog", "smoke"]):
        return "haze"
    if any(k in c for k in ["rain", "snow", "precipitation", "spray"]):
        return "weather"
    if any(k in c for k in ["glare", "bloom", "backlight", "headlight", "sun"]):
        return "glare"
    if any(k in c for k in ["dark", "night", "underexposed", "low light"]):
        return "low_light"
    if any(k in c for k in ["contrast", "washed", "dim"]):
        return "low_contrast"
    if "blur" in c:
        return "blur"
    if "occlu" in c:
        return "occlusion"
    if any(k in c for k in ["artifact", "blocky", "compression", "jpeg"]):
        return "compression"
    if any(k in c for k in ["noise", "grain", "speckle"]):
        return "sensor_noise"
    return "low_contrast"


def _normalize_category_entries(items, cat_name, start_idx, label_field):
    """Normalize a list of object category entries from W1 output.
    Returns (entries, next_obj_idx).
    """
    entries = []
    idx = start_idx
    for item in items:
        d = _as_dict(item)
        label = _clean_text(
            d.get(label_field) or d.get("label") or d.get("open_set_label") or ""
        )
        if not label:
            continue
        sector = _clean_text(d.get("sector") or d.get("location") or "")
        clarity = _normalize_clarity(
            d.get("clarity_level") or d.get("clarity") or ""
        )
        relevance = _clean_text(
            d.get("relevance_hint") or d.get("relevance") or "context_only"
        )
        appearance = _clean_text(d.get("appearance") or "")
        entries.append({
            "obj_id": f"OBJ_{idx:03d}",
            "category": cat_name,
            "label": label,
            "sector": sector,
            "clarity_level": clarity,
            "relevance_hint": relevance,
            "appearance": appearance,
        })
        idx += 1
    return entries, idx


def _default_region(sector: str, idx: int) -> Dict[str, Any]:
    return {
        "region_id": f"R{idx}",
        "sector": sector,
        "region_has_content": False,
        "clarity_level": "ambiguous",
        "degradation_evidence": [],
        "salient_cues": [],
        "coverage_note": "",
    }


def _build_canonical_evidence_catalog(scene_understanding: Dict[str, Any]) -> Dict[str, Any]:
    regions_out: List[Dict[str, Any]] = []
    notes_out: List[Dict[str, Any]] = []
    objects_out: List[Dict[str, Any]] = []

    for r in _as_list(scene_understanding.get("ego_centric_regions")):
        r = _as_dict(r)
        sig = "|".join([
            _clean_text(r.get("sector")),
            _clean_text(r.get("clarity_level")),
            ",".join(sorted([_clean_text(_as_dict(x).get("type")) for x in _as_list(r.get("degradation_evidence")) if _clean_text(_as_dict(x).get("type"))])),
            ",".join([_clean_text(x) for x in _as_list(r.get("salient_cues"))[:3]]),
        ])
        regions_out.append({
            "canonical_ref": _stable_id("ER_", sig),
            "region_id": _clean_text(r.get("region_id")),
            "sector": _clean_text(r.get("sector")),
            "clarity_level": _clean_text(r.get("clarity_level")),
            "top_degradation": [_clean_text(_as_dict(x).get("type")) for x in _as_list(r.get("degradation_evidence"))[:3]],
            "salient_cues": [_clean_text(x) for x in _as_list(r.get("salient_cues"))[:3]],
        })

    for n in _as_list(scene_understanding.get("visual_evidence_notes")):
        n = _as_dict(n)
        sig = "|".join([
            _clean_text(n.get("sector")),
            _clean_text(n.get("note_type")),
            _clean_text(n.get("note")),
        ])
        notes_out.append({
            "canonical_ref": _stable_id("EN_", sig),
            "note_id": _clean_text(n.get("note_id")),
            "sector": _clean_text(n.get("sector")),
            "note_type": _clean_text(n.get("note_type")),
            "note": _clean_text(n.get("note")),
        })

    for o in _as_list(scene_understanding.get("object_inventory")):
        o = _as_dict(o)
        # v11 BUGFIX: Preserve object label from either 'label' or 'open_set_label'
        obj_label = _clean_text(o.get("label") or o.get("open_set_label"))

        sig = "|".join([
            _clean_text(o.get("sector")),
            _clean_text(o.get("category")),
            obj_label,
            _clean_text(o.get("appearance")),
        ])
        obj_entry = {
            "canonical_ref": _stable_id("EO_", sig),
            "obj_id": _clean_text(o.get("obj_id")),
            "sector": _clean_text(o.get("sector")),
            "category": _clean_text(o.get("category")),
            "label": obj_label,  # Preserve the actual label
            "clarity_level": _clean_text(o.get("clarity_level")),
        }
        if _clean_text(o.get("relevance_hint")):
            obj_entry["relevance_hint"] = _clean_text(o.get("relevance_hint"))
        objects_out.append(obj_entry)

    return {"regions": regions_out, "notes": notes_out, "objects": objects_out}


def _build_ref_maps(catalog: dict) -> tuple:
    """Build lookup maps from catalog for ref projection."""
    region_map = {}
    note_map = {}
    obj_map = {}
    for rec in (catalog.get('regions') or []):
        d = rec if isinstance(rec, dict) else {}
        ref = (d.get('canonical_ref') or '').strip()
        rid = (d.get('region_id') or '').strip()
        sec = (d.get('sector') or '').strip()
        if ref:
            if rid:
                region_map[rid] = ref
            if sec:
                region_map[sec] = ref
    for rec in (catalog.get('notes') or []):
        d = rec if isinstance(rec, dict) else {}
        ref = (d.get('canonical_ref') or '').strip()
        nid = (d.get('note_id') or '').strip()
        if ref and nid:
            note_map[nid] = ref
    for rec in (catalog.get('objects') or []):
        d = rec if isinstance(rec, dict) else {}
        ref = (d.get('canonical_ref') or '').strip()
        oid = (d.get('obj_id') or '').strip()
        # v11 BUGFIX: Read from 'label' field (unified field name)
        label = (d.get('label') or d.get('open_set_label') or '').strip()
        if ref:
            if oid:
                obj_map[oid] = ref
            if label:
                obj_map[label] = ref
    return region_map, note_map, obj_map


def _compact_w1_for_v8_2(scene: dict, catalog: dict) -> dict:
    """Build a compact W1 representation for use in LLM prompts."""
    def _as_d(x):
        return x if isinstance(x, dict) else {}
    def _as_l(x):
        return x if isinstance(x, list) else []
    def _ct(s):
        return str(s).strip() if s is not None else ''

    regions_compact = []
    for r in _as_l(scene.get('ego_centric_regions')):
        d = _as_d(r)
        if not d.get('region_has_content'):
            continue
        regions_compact.append({
            'sector': _ct(d.get('sector')),
            'clarity': _ct(d.get('clarity_level')),
            'degradation': [_ct(_as_d(x).get('type')) for x in _as_l(d.get('degradation_evidence'))][:3],
            'cues': [_ct(x) for x in _as_l(d.get('salient_cues'))][:3],
        })
    objects_compact = []
    for o in _as_l(scene.get('object_inventory')):
        d = _as_d(o)
        lbl = _ct(d.get('label') or d.get('open_set_label'))
        if not lbl:
            continue
        objects_compact.append({
            'id': _ct(d.get('obj_id')),
            'cat': _ct(d.get('category')),
            'label': lbl,
            'sector': _ct(d.get('sector')),
            'clarity': _ct(d.get('clarity_level')),
        })
    canonical_refs = {}
    for bucket in ('regions', 'notes', 'objects'):
        for rec in _as_l(catalog.get(bucket)):
            d = _as_d(rec)
            ref = _ct(d.get('canonical_ref'))
            if ref:
                canonical_refs[ref] = {k: v for k, v in d.items() if k != 'canonical_ref'}
    return {
        'general_scene': _ct(scene.get('general_scene'))[:200],
        'regions': regions_compact,
        'objects': objects_compact[:20],
        'canonical_refs': canonical_refs,
    }


def build_taxonomy_manifest_v8_2() -> dict:
    """Build base taxonomy manifest (v8.2 base, extended by v10)."""
    return {
        'schema_version': SCHEMA_VERSION,
        'pl_defs': PL_DEFS,
        'mechanism_tags': MECHANISM_TAGS,
        'target_tags': TARGET_TAGS,
        'scope_tags': SCOPE_TAGS,
        'immediacy_bands': IMMEDIACY_BANDS,
        'region_sectors': REGION_SECTORS,
        'pl_slot_priors': PL_SLOT_PRIORS,
        'pl_target_to_allowed': PL_TARGET_TO_ALLOWED,
    }


def _refs_for_sector_and_types(
    evidence_index: dict,
    sectors: list,
    type_keywords: list,
) -> list:
    """Gather canonical refs from evidence_index matching sectors and type keywords."""
    def _ct(s):
        return str(s).strip() if s is not None else ''
    catalog = evidence_index.get('canonical_evidence_catalog') or {}
    by_sector = evidence_index.get('evidence_by_sector') or {}
    by_cat = evidence_index.get('evidence_by_category') or {}
    degradation_by_type = evidence_index.get('degradation_by_type') or {}

    refs = []
    seen = set()

    def _add(r):
        rr = _ct(r)
        if rr and rr not in seen:
            seen.add(rr)
            refs.append(rr)

    for sec in sectors:
        for r in (by_sector.get(sec) or []):
            _add(r)

    kw_lower = [k.lower().replace(' ', '_') for k in type_keywords]
    for kw in kw_lower:
        for r in (degradation_by_type.get(kw) or []):
            _add(r)
        for cat_key, cat_refs in by_cat.items():
            if kw in cat_key.lower():
                for r in cat_refs:
                    _add(r)

    # Also scan catalog directly for matching salient_cues or labels
    for bucket in ('regions', 'objects', 'notes'):
        for rec in (catalog.get(bucket) or []):
            d = rec if isinstance(rec, dict) else {}
            ref = _ct(d.get('canonical_ref'))
            if not ref:
                continue
            blob = json.dumps(d, ensure_ascii=False).lower()
            sec = _ct(d.get('sector'))
            if sec not in sectors:
                continue
            if any(kw in blob for kw in kw_lower):
                _add(ref)

    return refs


def _choose_scope_from_refs_and_priors(refs: list, priors: dict, catalog: dict) -> str:
    """Infer the best export_scope from evidence refs and PL taxonomy priors."""
    def _ct(s):
        return str(s).strip() if s is not None else ''
    def _as_l(x):
        return x if isinstance(x, list) else []

    preferred = [_ct(s) for s in _as_l(priors.get('preferred_scope_tags'))]
    sector_counts: dict = {}
    for ref in refs:
        for bucket in ('regions', 'objects', 'notes'):
            for rec in _as_l(catalog.get(bucket)):
                d = rec if isinstance(rec, dict) else {}
                if _ct(d.get('canonical_ref')) == ref:
                    sec = _ct(d.get('sector'))
                    if sec:
                        sector_counts[sec] = sector_counts.get(sec, 0) + 1
    if not sector_counts:
        return preferred[0] if preferred else 'front_center'
    # Prefer sectors that are in taxonomy priors AND have most evidence
    ranked = sorted(sector_counts.keys(), key=lambda s: (
        0 if s in preferred else 1,
        -sector_counts[s],
        s
    ))
    return ranked[0] if ranked else (preferred[0] if preferred else 'front_center')


def _derive_supporting_scopes(refs: list, catalog: dict, primary_scope: str) -> list:
    """Derive supporting_scopes from evidence refs, excluding the primary scope."""
    def _ct(s):
        return str(s).strip() if s is not None else ''
    def _as_l(x):
        return x if isinstance(x, list) else []

    seen = set()
    scopes = []
    for ref in refs:
        for bucket in ('regions', 'objects', 'notes'):
            for rec in _as_l(catalog.get(bucket)):
                d = rec if isinstance(rec, dict) else {}
                if _ct(d.get('canonical_ref')) == ref:
                    sec = _ct(d.get('sector'))
                    if sec and sec != primary_scope and sec not in seen:
                        seen.add(sec)
                        scopes.append(sec)
    return scopes[:3]


def _project_refs_to_canonical(refs: List[Any], catalog: Dict[str, Any]) -> List[str]:
    region_map, note_map, obj_map = _build_ref_maps(catalog)
    out: List[str] = []
    for x in refs:
        s = _clean_text(x)
        if not s:
            continue
        if s.startswith("ER_") or s.startswith("EN_") or s.startswith("EO_"):
            out.append(s)
            continue
        if s in region_map:
            out.append(region_map[s])
        elif s in note_map:
            out.append(note_map[s])
        elif s in obj_map:
            out.append(obj_map[s])
    uniq: List[str] = []
    seen = set()
    for r in out:
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def normalize_w1(obj: Dict[str, Any], raw: str, err: Dict[str, Any], dbg: Dict[str, Any]) -> Dict[str, Any]:
    w1a = _as_dict(obj.get("w1a"))
    scene: Dict[str, Any] = {
        "general_scene": _clean_text(w1a.get("general_scene"))[:200],
        "ego_centric_regions": [],
        "object_inventory": [],
        "visual_evidence_notes": [],
        "w1_quality_meta": {
            "num_nonempty_regions": 0,
            "num_objects": 0,
            "num_notes": 0,
            "is_parse_recovered": bool(dbg.get("repair_used")),
            "is_weak_recovery": False,
            "parse_path_meta": {
                "direct_parse_ok": not bool(dbg.get("repair_used")),
                "repair_used": bool(dbg.get("repair_used")),
                "rewrap_used": False,
                "weak_recovery_used": False,
                "stage_label": "W1_parse_repaired" if bool(dbg.get("repair_used")) else "W1_parse_direct",
            },
        },
    }

    sector_map = {sec: _default_region(sec, i + 1) for i, sec in enumerate(REGION_SECTORS)}
    for sec_item in _as_list(w1a.get("sectors")):
        d = _as_dict(sec_item)
        sector = _clean_text(d.get("sector"))
        if sector not in sector_map:
            continue
        entry = sector_map[sector]
        entry["region_has_content"] = True
        entry["clarity_level"] = _normalize_clarity(d.get("clarity_level"))
        de_list: List[Dict[str, Any]] = []
        for de in _as_list(d.get("degradation_evidence")):
            dd = _as_dict(de)
            cues = _clean_text(dd.get("cues"))
            de_list.append({
                "type": _normalize_degr_type(dd.get("type"), cues),
                "severity": _normalize_severity(dd.get("severity")),
                "cues": cues,
            })
        entry["degradation_evidence"] = de_list
        entry["salient_cues"] = [_clean_text(x) for x in _as_list(d.get("salient_cues")) if _clean_text(x)][:5]
        entry["coverage_note"] = _clean_text(d.get("coverage_note"))
    scene["ego_centric_regions"] = [sector_map[sec] for sec in REGION_SECTORS]

    categories = _as_dict(w1a.get("categories"))
    obj_idx = 1
    for category_key, cat_name, label_field in [
        ("lane_road", "lane_road", "label"),
        ("vehicles", "vehicle", "open_set_label"),
        ("vrus", "vru", "open_set_label"),
        ("traffic_controls", "traffic_control", "open_set_label"),
        ("static_obstacles", "static_obstacle", "open_set_label"),
        ("open_set_items", "open_set", "open_set_label"),
    ]:
        entries, obj_idx = _normalize_category_entries(_as_list(categories.get(category_key)), cat_name, obj_idx, label_field)
        scene["object_inventory"].extend(entries)

    note_idx = 1
    for r in scene["ego_centric_regions"]:
        for de in _as_list(r.get("degradation_evidence")):
            dd = _as_dict(de)
            note = {
                "sector": _clean_text(r.get("sector")),
                "note_type": "degradation_evidence",
                "note": f"{_clean_text(dd.get('type'))}({_clean_text(dd.get('severity'))}): {_clean_text(dd.get('cues'))}"[:220],
                "note_id": f"N{note_idx}",
            }
            scene["visual_evidence_notes"].append(note)
            note_idx += 1

    scene["w1_quality_meta"]["num_nonempty_regions"] = sum(1 for r in scene["ego_centric_regions"] if r.get("region_has_content"))
    scene["w1_quality_meta"]["num_objects"] = len(scene["object_inventory"])
    scene["w1_quality_meta"]["num_notes"] = len(scene["visual_evidence_notes"])

    catalog = _build_canonical_evidence_catalog(scene)
    return {
        "scene_understanding": scene,
        "canonical_evidence_catalog": catalog,
        "_debug_json": dbg,
        "_raw": raw[:4000],
        "_error": err,
    }


def run_w1() -> Tuple[Dict[str, Any], str]:
    print('[TIMING] run_w1: Building messages...')
    messages = [
        {"role": "system", "content": "Output one strict JSON object only."},
        {"role": "user", "content": [_image_content_item(), {"text": W1_PROMPT}]},
    ]
    print('[TIMING] run_w1: Calling VLM API...')
    raw = call_qwen_mm(messages, temperature=TEMPERATURE_W1, top_p=TOP_P_W1, max_tokens=MAX_TOKENS_W1)
    print(f'[TIMING] run_w1: VLM API returned {len(raw)} chars')
    obj, err_msg, dbg = parse_json_lenient(raw, stage_name="W1")
    print(f'[TIMING] run_w1: JSON parsed, obj is {"valid" if obj else "None"}')
    if obj is None:
        # Fail closed explicitly; never silently reinterpret parse failure as a clean scene.
        scene = {
            "general_scene": "",
            "ego_centric_regions": [_default_region(sec, i + 1) for i, sec in enumerate(REGION_SECTORS)],
            "object_inventory": [],
            "visual_evidence_notes": [],
            "w1_quality_meta": {
                "num_nonempty_regions": 0,
                "num_objects": 0,
                "num_notes": 0,
                "is_parse_recovered": False,
                "is_weak_recovery": False,
                "w1_failed": True,
                "parse_path_meta": {
                    "direct_parse_ok": False,
                    "repair_used": False,
                    "rewrap_used": False,
                    "weak_recovery_used": False,
                    "stage_label": "W1_parse_failed_fail_closed",
                },
            },
        }
        catalog = _build_canonical_evidence_catalog(scene)
        return {
            "w1_failed": True,
            "w1_failure_reason": _clean_text(err_msg) or "w1_json_parse_failed",
            "scene_understanding": scene,
            "canonical_evidence_catalog": catalog,
            "_debug_json": dbg,
            "_raw": raw[:4000],
            "_error": {"message": err_msg},
        }, raw
    return normalize_w1(obj, raw, None, dbg), raw


def _dedup_preserve(items: List[str], max_n: Optional[int] = None) -> List[str]:
    out: List[str] = []
    seen = set()
    for x in items:
        xx = _clean_text(x)
        if xx and xx not in seen:
            seen.add(xx)
            out.append(xx)
        if max_n is not None and len(out) >= max_n:
            break
    return out


def _dedup_dicts_by_key(items: List[Dict[str, Any]], key: str) -> List[Dict[str, Any]]:
    """Deduplicate a list of dicts by a stable string key while preserving order.

    Items with empty/missing keys are kept once based on a JSON-stable snapshot to
    avoid silently dropping challenge/package records during normalization.
    """
    out: List[Dict[str, Any]] = []
    seen_keys: set = set()
    seen_fallback: set = set()
    for it in items or []:
        d = _as_dict(it)
        k = _clean_text(d.get(key))
        if k:
            if k in seen_keys:
                continue
            seen_keys.add(k)
            out.append(d)
            continue
        sig = json.dumps(d, ensure_ascii=False, sort_keys=True)
        if sig in seen_fallback:
            continue
        seen_fallback.add(sig)
        out.append(d)
    return out


def build_w1_consistency_meta(w1_norm: Dict[str, Any], extra_w1_trials: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    if not extra_w1_trials:
        scene = _as_dict(w1_norm.get("scene_understanding"))
        return {
            "enabled": False,
            "num_trials": 1,
            "region_coverage_ratio": round(float(_as_dict(scene.get("w1_quality_meta")).get("num_nonempty_regions", 0)) / max(1, len(REGION_SECTORS)), 4),
            "direct_parse_ok": bool(_as_dict(_as_dict(scene.get("w1_quality_meta")).get("parse_path_meta")).get("direct_parse_ok")),
            "key_evidence_stability": 1.0,
        }
    region_counts = []
    direct_ok = []
    for ww in extra_w1_trials:
        scene = _as_dict(_as_dict(ww).get("scene_understanding"))
        region_counts.append(float(_as_dict(scene.get("w1_quality_meta")).get("num_nonempty_regions", 0)))
        direct_ok.append(1.0 if bool(_as_dict(_as_dict(scene.get("w1_quality_meta")).get("parse_path_meta")).get("direct_parse_ok")) else 0.0)
    return {
        "enabled": True,
        "num_trials": len(extra_w1_trials),
        "region_coverage_ratio": round(sum(region_counts) / max(1, len(region_counts) * len(REGION_SECTORS)), 4),
        "direct_parse_ok_ratio": round(sum(direct_ok) / max(1, len(direct_ok)), 4),
        "key_evidence_stability": round(min(1.0, sum(region_counts) / max(1, len(region_counts) * len(REGION_SECTORS))), 4),
    }


def run_w1_light_consensus() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    w1_primary, _ = run_w1()
    if bool(_as_dict(w1_primary).get('w1_failed')):
        meta = build_w1_consistency_meta(w1_primary)
        meta['w1_failed'] = True
        meta['consensus_status'] = 'fail_closed'
        return w1_primary, meta
    if not ENABLE_W1_LIGHT_CONSENSUS:
        return w1_primary, build_w1_consistency_meta(w1_primary)
    trials = [w1_primary]
    for _ in range(max(0, W1_LIGHT_TRIALS - 1)):
        ww, _ = run_w1()
        trials.append(ww)
    return w1_primary, build_w1_consistency_meta(w1_primary, trials)


def _build_w1_fail_closed_teacher_full(
    w1_norm: Dict[str, Any],
    w1_consistency_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    w1 = _as_dict(w1_norm)
    failure_reason = (
        _clean_text(w1.get('w1_failure_reason')) or
        _clean_text(_as_dict(w1.get('_error')).get('message')) or
        'w1_parse_failure'
    )
    trigger_status = {
        'full_triggers_empty': True,
        'core_triggers_empty': True,
        'full_hypotheses_empty': True,
        'core_hypotheses_empty': True,
        'all_trial_packages_empty': True,
        'no_trigger_hard_gate_fired': False,
        'scene_has_degradation': False,
        'w1_failed': True,
    }
    semantic_report = {
        'schema_version': 'semantic_verification_report_v11',
        'semantic_verifier_note': SEMANTIC_VERIFIER_NOTE,
        'verifier_mode': 'judge_backed_strict',
        'w1_failed': True,
        'w1_failure_reason': failure_reason,
        'no_trigger_hard_gate_fired': False,
        'clean_scene_abstention_applied': False,
        'claims': [],
        'summary': {
            'num_candidates': 0,
            'num_retained': 0,
            'semantic_fallback_attempted': False,
            'rejections_by_reason': {'rejected_w1_failure': 1},
            'judge_available_rate': 0.0,
            'judge_verified_rate': 0.0,
            'judge_unavailable_count': 0,
            'activation_pass_rate': 0.0,
            'mechanism_pass_rate': 0.0,
            'citation_complete_rate': 0.0,
        },
    }
    uncertainty_report = {
        'schema_version': 'uncertainty_report_v11',
        'calibration_formulation': 'evidence_inspired_conflict_ignorance_calibration',
        'formalism_note': UNCERTAINTY_FORMULATION_NOTE,
        'w1_failed': True,
        'claims': [],
        'summary': {
            'num_candidates': 0,
            'num_retained': 0,
            'mean_belief': 0.0,
            'mean_conflict': 0.0,
            'mean_ignorance': 1.0,
            'abstention_under_ignorance_rate': 1.0,
        },
    }
    return {
        'schema_version': SCHEMA_VERSION,
        'frame_id': _generate_stable_frame_id(IMAGE_URL, IMAGE_FILE),
        'image_path': IMAGE_FILE or '',
        'image_url': IMAGE_URL or '',
        'pipeline_revision': 'verifier_first_v11',
        'clean_scene': False,
        'clean_scene_reason': '',
        'abstention_applied': True,
        'abstention_reason': 'w1_parse_failure',
        'w1_failed': True,
        'w1_failure_reason': failure_reason,
        'scene_understanding': _as_dict(w1.get('scene_understanding')),
        'canonical_evidence_catalog': _as_dict(w1.get('canonical_evidence_catalog')),
        'trigger_conditions_full': [],
        'trigger_conditions_core': [],
        'trigger_status': trigger_status,
        'coarse_challenges_full': [],
        'coarse_challenges_core': [],
        'challenge_priority_summary': [],
        'challenge_pl_relations': [],
        'pl_hypotheses_full': [],
        'pl_hypotheses_core': [],
        'retained_pl_exports': [],
        'semantic_verification_report': semantic_report,
        'uncertainty_report': uncertainty_report,
        'teacher_quality_meta': {
            'num_trigger_conditions_full': 0,
            'num_trigger_conditions_core': 0,
            'num_coarse_challenges_core': 0,
            'num_pl_hypotheses_core': 0,
            'num_retained_pl_exports': 0,
            'num_primary_retained': 0,
            'num_secondary_retained': 0,
            'num_background_retained': 0,
            'avg_pl_support_score': 0.0,
            'avg_package_exportability_score': 0.0,
            'canonical_ref_integrity': 1.0,
            'empty_export_detected': False,
            'no_trigger_hard_gate_fired': False,
            'clean_scene_abstention_applied': False,
            'semantic_verification_retained_count': 0,
            'semantic_rejections_by_reason': {'rejected_w1_failure': 1},
            'w1_failed': True,
        },
        'w1_consistency_meta': _as_dict(w1_consistency_meta or {}),
    }




# ============================================================
# V10 semantic-layer prompts
# ============================================================
SCENE_CHALLENGE_DISCOVERY_PROMPT_V11 = '''
You are a scene challenge analyst for SOTIF (Safety of the Intended Functionality, ISO 21448).
Your task: given a compact scene description and canonical evidence, identify coarse-level perception challenges present in this driving frame.

Critical rule - honesty over completeness:
- If the scene is visually clear with no meaningful degradation evidence, you MUST output an empty list: {"coarse_challenges": []}.
- Do NOT fabricate challenges. Only report what is directly supported by visible degradation evidence.
- A challenge must be grounded in at least one canonical evidence ref (ER_/EO_/EN_) with severity medium or high.
- Do NOT include challenges solely because they are theoretically possible. Require visible evidence.

Rules:
- Output JSON only. No explanation outside the JSON.
- Each challenge must correspond to one of the predefined challenge_type values.
- challenge_priority_score: float [0,1]. Higher = more safety-critical.
- challenge_confidence: float [0,1]. How certain you are this challenge is present.
- focal_regions: list of affected REGION_SECTORS.
- focal_objects: list of affected object types.
- evidence_refs: canonical evidence IDs (ER_/EO_/EN_ prefixed) from the input.
- priority_rationale: one concise sentence explaining the priority score.
- Do NOT mention risk, accidents, control advice, or recommendations.

Allowed challenge_type values:
  lane_cue_visibility, object_detail_washout, traffic_control_discernibility,
  vru_low_detail_observability, free_space_ambiguity, drivable_boundary_ambiguity,
  topology_cue_ambiguity

## Advanced Semantic Aggregation Requirements (v11):

When generating challenge_text, perform multi-factor causal reasoning:

1. **Simple scenarios** (single degradation factor):
   - Format: "X due to Y"
   - Example: "Faint traffic signs due to haze"

2. **Complex scenarios** (multiple interacting factors):
   - Format: "Factor1 + Factor2 + Factor3 → Consequence"
   - Example: "Pedestrian preparing to cross (EO_xxx) + vehicle occlusion (ER_yyy) → VRU observability limitation in right-front region"
   - Example: "Heavy rain (ER_aaa) + nighttime (EN_bbb) + oncoming headlights (EO_ccc) → severe visibility degradation with glare interference"

3. **Causal chain tracing**:
   - Identify primary degradation factors from W1 evidence
   - Analyze interaction effects (e.g., rain + night → compounded visibility loss)
   - Trace causal chains (e.g., glare → misdetection → trajectory error)

4. **Evidence citation**:
   - Every factor mentioned in challenge_text MUST have corresponding evidence_refs
   - Use evidence IDs in parentheses: "(ER_xxx)", "(EO_yyy)"

## Examples of Complex TC Text:

Good (complex multi-factor):
- "Construction debris (EO_aaa) + temporary barriers (EO_bbb) + equipment occlusion (ER_ccc) → drivable area boundary obscured in right roadside"
- "Pedestrian at crosswalk (EO_xxx) + parked vehicle blocking view (ER_yyy) + low contrast clothing (EN_zzz) → VRU detection challenge in front-right region"

Acceptable (simple single-factor):
- "Haze (ER_xxx) reduces distant sign clarity (EO_yyy)"

Poor (no causal structure):
- "Traffic signs are hard to see"

Prioritize complex multi-factor aggregation when multiple evidence items interact.

Return:
{
  "coarse_challenges": [
    {
      "challenge_id": "CH_01",
      "challenge_type": "<one of the allowed types>",
      "challenge_text": "<concise description with causal reasoning>",
      "challenge_priority_score": 0.0,
      "challenge_confidence": 0.0,
      "focal_regions": ["front_center"],
      "focal_objects": [],
      "evidence_refs": [],
      "priority_rationale": "<one sentence>"
    }
  ]
}

Guidelines:
- If no degradation evidence exists, return {"coarse_challenges": []} immediately.
- Include only challenges with challenge_confidence >= 0.45 AND at least one evidence_ref.
- Use the image and INPUT_JSON evidence to ground each challenge.
- Each challenge_type may appear at most once.
- Order by challenge_priority_score descending.
'''.strip()


PL_HYPOTHESIS_REASONING_PROMPT_V10 = '''
You are a SOTIF perception limitation analyst.
Your task: given the coarse scene challenges and PL taxonomy, reason about which Perception Limitations (PLs) are likely active in this frame.

Rules:
- Output JSON only. No explanation outside the JSON.
- pl_key must be one of the keys in the taxonomy PL dict.
- pl_support_score: float [0,1]. Weighted evidence strength for this PL.
- supported_by_challenges: list of challenge_id values that support this PL.
- Each contribution entry must have challenge_id and challenge_to_pl_contribution [0,1].
- hypothesis_rationale: one concise sentence.
- Do NOT mention risk, accidents, control advice, or recommendations.

Return:
{
  "pl_hypotheses": [
    {
      "pl_key": "PL_lane_boundary_perception_limitation",
      "pl_support_score": 0.0,
      "supported_by_challenges": ["CH_01"],
      "challenge_to_pl_contributions": [
        {"challenge_id": "CH_01", "challenge_to_pl_contribution": 0.0}
      ],
      "hypothesis_rationale": "<one sentence>"
    }
  ]
}

Guidelines:
- Only include PLs with pl_support_score >= 0.30.
- Use CHALLENGE_TYPE_TO_PL mapping from taxonomy to guide PL selection.
- A PL may be supported by multiple challenges.
- Order by pl_support_score descending.
'''

PL_STRUCTURED_PACKAGE_PROMPT_V10 = f'''
You are generating a teacher-side evidence package for one PL hypothesis.

Goal:
Using the linked coarse scene challenges, the PL taxonomy, and the frame evidence, produce an evidence-grounded package.

Important:
- Output JSON only.
- Distinguish candidate structure from structured export.
- candidate_* fields may be filled even when package_mode is evidence_only.
- structured_* fields should only be filled if the structure is stable enough to export.
- Do not mention risk, hazards, accidents, or control advice.
- Use only canonical evidence refs provided in the input.
- supporting_scopes may include nearby supporting regions beyond the primary scope.

Return:
{{
  "pl_package": {{
    "pl_key": "...",
    "package_mode": "structured|evidence_only|rejected",
    "pl_status": "supported|partially_supported|weakly_supported|rejected",
    "soft_strength": 0.00,
    "priority": 0.00,
    "challenge_explanation": "...",
    "supporting_challenges": ["CH_01"],
    "dominant_focal_type": "object|region",
    "dominant_focal_refs": ["EO_..."],
    "candidate_target": "lane_boundary|drivable_boundary|vru|traffic_control|object_identity|topology|free_space",
    "candidate_scope": "front_left|front_center|front_right|left_adjacent_lane|right_adjacent_lane|left_roadside|right_roadside|far_ahead|global_scene",
    "candidate_immediacy": "ego_proximal|near_forward|roadside_near|mid_range|far_ahead|global_scene",
    "candidate_mechanisms": ["..."],
    "structured_target": "...",
    "structured_scope": "...",
    "structured_immediacy": "...",
    "structured_mechanisms": ["..."],
    "supporting_scopes": ["..."],
    "evidence_refs_core": ["ER_...","EO_...","EN_..."],
    "evidence_refs_context": ["ER_...","EO_...","EN_..."],
    "why_not_structured": "...",
    "evidence_groundedness": 0.00,
    "candidate_structure_quality": 0.00,
    "structured_export_stability": 0.00,
    "package_confidence": 0.00
  }}
}}
'''.strip()


def build_w1_evidence_index(w1_norm: Dict[str, Any]) -> Dict[str, Any]:
    catalog = _as_dict(w1_norm.get("canonical_evidence_catalog"))
    by_sector: Dict[str, List[str]] = {sec: [] for sec in REGION_SECTORS}
    by_category: Dict[str, List[str]] = {}
    degradation_by_type: Dict[str, List[str]] = {}
    for rec in _as_list(catalog.get("regions")):
        d = _as_dict(rec)
        ref = _clean_text(d.get("canonical_ref"))
        sec = _clean_text(d.get("sector"))
        if ref and sec in by_sector:
            by_sector[sec].append(ref)
        for typ in _as_list(d.get("top_degradation")):
            t = _clean_text(typ)
            if ref and t:
                degradation_by_type.setdefault(t, []).append(ref)
    for rec in _as_list(catalog.get("notes")):
        d = _as_dict(rec)
        ref = _clean_text(d.get("canonical_ref"))
        sec = _clean_text(d.get("sector"))
        note = _clean_text(d.get("note")).lower()
        if ref and sec in by_sector:
            by_sector[sec].append(ref)
        for t in ["glare", "haze", "low_light", "low_contrast", "occlusion", "motion_blur", "underexposure", "topology_complexity"]:
            if t.replace("_", " ") in note or t in note:
                degradation_by_type.setdefault(t, []).append(ref)
    for rec in _as_list(catalog.get("objects")):
        d = _as_dict(rec)
        ref = _clean_text(d.get("canonical_ref"))
        sec = _clean_text(d.get("sector"))
        cat = _clean_text(d.get("category"))
        label = _clean_text(d.get("open_set_label"))
        if ref and sec in by_sector:
            by_sector[sec].append(ref)
        if ref and cat:
            by_category.setdefault(cat, []).append(ref)
        if ref and label:
            by_category.setdefault(f"label:{label}", []).append(ref)
    return {
        "canonical_evidence_catalog": catalog,
        "evidence_by_sector": {k: _dedup_preserve(v, max_n=50) for k, v in by_sector.items()},
        "evidence_by_category": {k: _dedup_preserve(v, max_n=50) for k, v in by_category.items()},
        "degradation_by_type": {k: _dedup_preserve(v, max_n=50) for k, v in degradation_by_type.items()},
    }


def _find_catalog_record(catalog: Dict[str, Any], ref: str) -> Dict[str, Any]:
    rr = _clean_text(ref)
    for bucket in ("regions", "objects", "notes"):
        for rec in _as_list(catalog.get(bucket)):
            d = _as_dict(rec)
            if _clean_text(d.get("canonical_ref")) == rr:
                return d
    return {}


def _challenge_signature(item: Dict[str, Any]) -> str:
    return _clean_text(item.get("challenge_type"))


def infer_causal_links_to_w1(
    challenge_type: str,
    challenge_item: Dict[str, Any],
    observed_w1_types: set
) -> List[Dict[str, Any]]:
    """
    V13新增: 推断TC挑战与W1降质的因果链接

    基于CHALLENGE_TO_W1_CAUSAL_MAP和实际观察到的W1类型，
    推断挑战的因果来源。

    【方案A】只返回在场景中实际观察到的W1原因，确保所有因果链接
    都是从图像中推理出来的，避免Student模型学习虚假的因果关系。

    Args:
        challenge_type: 挑战类型
        challenge_item: 挑战详情（包含evidence_refs等）
        observed_w1_types: 实际观察到的W1降质类型集合

    Returns:
        因果链接列表，每个链接包含：
        - w1_degradation_type: W1降质类型
        - causal_strength: 因果强度 (primary/secondary)
        - observed: 始终为True（只返回observed的链接）
        - reasoning: 因果推理说明
    """
    causal_map = CHALLENGE_TO_W1_CAUSAL_MAP.get(challenge_type, [])

    causal_links = []
    for w1_type, strength in causal_map:
        # 【方案A修改】只处理在场景中观察到的W1类型
        if w1_type not in observed_w1_types:
            continue

        # 生成因果推理说明
        reasoning_templates = {
            'lane_cue_visibility': {
                'low_light': 'Low lighting reduces visibility of lane markings and crosswalks',
                'low_contrast': 'Low contrast makes lane boundaries difficult to distinguish',
                'lane_cue_weakness': 'Weakened lane cues due to fading or wear',
                'haze_visibility': 'Haze reduces overall visibility of lane features',
                'partial_occlusion': 'Partial occlusion blocks view of lane markings',
            },
            'drivable_boundary_ambiguity': {
                'low_light': 'Low lighting obscures drivable area boundaries',
                'glare': 'Glare interferes with boundary perception',
                'low_contrast': 'Low contrast blurs boundary edges',
                'partial_occlusion': 'Occlusion blocks view of road edges',
                'roadside_screening': 'Roadside objects screen boundary features',
            },
            'topology_cue_ambiguity': {
                'haze': 'Haze obscures distant topology features',
                'haze_visibility': 'Reduced visibility affects topology understanding',
                'topology_complexity': 'Complex topology increases ambiguity',
                'low_contrast': 'Low contrast makes topology features unclear',
                'low_light': 'Low lighting reduces topology cue visibility',
            },
            'traffic_control_discernibility': {
                'low_light': 'Low lighting makes traffic signs difficult to read',
                'glare': 'Glare from lights interferes with sign recognition',
                'glare_backlight': 'Backlight glare washes out sign details',
                'haze_visibility': 'Haze reduces visibility of distant signs',
                'partial_occlusion': 'Occlusion blocks view of traffic control devices',
            },
            'object_detail_washout': {
                'haze': 'Haze washes out object details',
                'low_light': 'Low lighting reduces object detail visibility',
                'glare_backlight': 'Backlight glare obscures object features',
                'low_contrast': 'Low contrast reduces object detail clarity',
            },
            'vru_low_detail_observability': {
                'haze_visibility': 'Reduced visibility affects VRU detection',
                'low_contrast': 'Low contrast makes VRUs hard to distinguish',
                'partial_occlusion': 'Occlusion blocks view of VRUs',
                'roadside_screening': 'Roadside objects screen VRUs',
                'low_light': 'Low lighting reduces VRU visibility',
                'glare_backlight': 'Backlight glare obscures VRU details',
            },
            'free_space_ambiguity': {
                'low_contrast': 'Low contrast makes free space boundaries unclear',
                'partial_occlusion': 'Occlusion creates ambiguity in free space',
                'roadside_screening': 'Roadside screening obscures free space',
                'haze_visibility': 'Haze reduces free space visibility',
                'low_light': 'Low lighting makes free space assessment difficult',
            },
        }

        reasoning = reasoning_templates.get(challenge_type, {}).get(
            w1_type,
            f'{challenge_type} is causally linked to {w1_type}'
        )

        causal_links.append({
            'w1_degradation_type': w1_type,
            'causal_strength': strength,
            'observed': True,  # 【方案A】所有链接都是observed
            'reasoning': reasoning,
        })

    # 按照strength优先排序（不需要按observed排序，因为全部都是observed）
    causal_links.sort(key=lambda x: (
        0 if x['causal_strength'] == 'primary' else 1,  # primary排前面
        x['w1_degradation_type']
    ))

    return causal_links


class ExportValidationError(RuntimeError):
    pass


def _severity_score_from_blob(blob: str) -> float:
    b = (blob or '').lower()
    score = 0.0
    if 'high' in b:
        score += 0.9
    elif 'medium' in b:
        score += 0.6
    elif 'low' in b:
        score += 0.3
    if 'glare' in b or 'occlusion' in b:
        score += 0.1
    return max(0.0, min(1.0, score))


def _task_relevance_for_challenge_type(ctype: str) -> float:
    mapping = {
        'lane_cue_visibility': 0.95,
        'free_space_ambiguity': 0.92,
        'drivable_boundary_ambiguity': 0.90,
        'object_detail_washout': 0.88,
        'traffic_control_discernibility': 0.82,
        'vru_low_detail_observability': 0.86,
        'topology_cue_ambiguity': 0.78,
    }
    return mapping.get(_clean_text(ctype), 0.70)


def _spatial_immediacy_from_regions(regions: List[str]) -> float:
    regs = {_clean_text(r) for r in regions}
    if regs & {'front_center', 'front_left', 'front_right'}:
        return 0.95
    if regs & {'right_roadside', 'left_roadside', 'right_adjacent_lane', 'left_adjacent_lane'}:
        return 0.82
    if 'far_ahead' in regs:
        return 0.68
    return 0.55


def score_scene_challenge_priority(challenge: Dict[str, Any], evidence_index: Dict[str, Any], taxonomy_manifest: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    d = _as_dict(challenge)
    catalog = _as_dict(evidence_index.get('canonical_evidence_catalog'))
    refs = _as_list(d.get('evidence_refs'))
    regs = [_clean_text(r) for r in _as_list(d.get('focal_regions')) if _clean_text(r)]
    if not regs:
        regs = [_clean_text(_find_catalog_record(catalog, r).get('sector')) for r in refs if _clean_text(_find_catalog_record(catalog, r).get('sector'))]
    evidence_blobs = [json.dumps(_find_catalog_record(catalog, r), ensure_ascii=False, sort_keys=True) for r in refs]
    sev_scores = [_severity_score_from_blob(b) for b in evidence_blobs]
    evidence_severity = round(sum(sev_scores) / max(1, len(sev_scores)), 4)
    focality = 1.0 if _as_list(d.get('focal_objects')) else (0.82 if regs else 0.60)
    immediacy = _spatial_immediacy_from_regions(regs)
    task_rel = _task_relevance_for_challenge_type(_clean_text(d.get('challenge_type')))
    corroboration = min(1.0, (len(_dedup_preserve(refs, max_n=99)) / 6.0))
    priority = round(max(0.0, min(1.0,
        0.30 * evidence_severity +
        0.20 * focality +
        0.20 * immediacy +
        0.20 * task_rel +
        0.10 * corroboration
    )), 4)
    rationale = (
        f"severity={evidence_severity:.2f}, focality={focality:.2f}, "
        f"immediacy={immediacy:.2f}, task_relevance={task_rel:.2f}, corroboration={corroboration:.2f}"
    )
    return {
        'challenge_priority_score': priority,
        'priority_rationale': rationale,
        'challenge_priority_components': {
            'evidence_severity_score': evidence_severity,
            'focality_score': focality,
            'spatial_immediacy_score': immediacy,
            'task_relevance_score': task_rel,
            'multi_evidence_corroboration': round(corroboration, 4),
        },
    }




def normalize_scene_challenges(obj: Optional[Dict[str, Any]], w1_norm: Dict[str, Any], raw: str = '', dbg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    catalog = _as_dict(w1_norm.get('canonical_evidence_catalog'))
    evidence_index = build_w1_evidence_index(w1_norm)
    # --- Tolerant pre-normalization: map LLM variant field names to canonical names ---
    def _coerce_challenge_item(d: Dict[str, Any]) -> Dict[str, Any]:
        """Accept LLM output variants like {challenge, evidence, priority} and map to standard fields."""
        d = dict(d)
        # challenge_text: accept 'challenge', 'challenge_text', 'description'
        if not d.get('challenge_text'):
            d['challenge_text'] = _clean_text(d.get('challenge') or d.get('description') or '')
        # challenge_type: infer from text if missing or invalid
        if _clean_text(d.get('challenge_type')) not in CHALLENGE_TYPES:
            text_lower = _clean_text(d.get('challenge_text')).lower()
            if any(w in text_lower for w in ['lane mark', 'lane line', 'lane cue', 'road marking']):
                d['challenge_type'] = 'lane_cue_visibility'
            elif any(w in text_lower for w in ['vru', 'cyclist', 'pedestrian', 'vulnerable']):
                d['challenge_type'] = 'vru_low_detail_observability'
            elif any(w in text_lower for w in ['traffic light', 'traffic sign', 'traffic control', 'signal', 'signage']):
                d['challenge_type'] = 'traffic_control_discernibility'
            elif any(w in text_lower for w in ['free space', 'occupancy', 'adjacent lane', 'occlusion']):
                d['challenge_type'] = 'free_space_ambiguity'
            elif any(w in text_lower for w in ['drivable', 'boundary', 'guardrail', 'road edge', 'curb']):
                d['challenge_type'] = 'drivable_boundary_ambiguity'
            elif any(w in text_lower for w in ['topology', 'intersection', 'junction']):
                d['challenge_type'] = 'topology_cue_ambiguity'
            elif any(w in text_lower for w in ['glare', 'vehicle', 'object', 'detail', 'washout', 'tail.?light', 'tail light']):
                d['challenge_type'] = 'object_detail_washout'
            else:
                d['challenge_type'] = 'lane_cue_visibility'  # safe default
        # evidence_refs: accept 'evidence' as plain text, extract canonical refs or map to sector refs
        if not _as_list(d.get('evidence_refs')):
            ev_text = _clean_text(d.get('evidence') or '')
            # Try to extract explicit canonical refs (ER_/EO_/EN_)
            import re as _re
            found_refs = _re.findall(r'\b((?:ER|EO|EN)_[A-Za-z0-9]+)\b', ev_text)
            if found_refs:
                d['evidence_refs'] = found_refs
            else:
                # Map region mentions (R1-R8) to canonical ER_ refs
                region_map = {f'R{i+1}': rec.get('canonical_ref') for i, rec in enumerate(_as_list(catalog.get('regions')))}
                obj_map = {f'O{i+1}': rec.get('canonical_ref') for i, rec in enumerate(_as_list(catalog.get('objects')))}
                note_map = {f'N{i+1}': rec.get('canonical_ref') for i, rec in enumerate(_as_list(catalog.get('notes')))}
                merged_refs = []
                for key, cref in {**region_map, **obj_map, **note_map}.items():
                    if key in ev_text and cref:
                        merged_refs.append(_clean_text(cref))
                d['evidence_refs'] = merged_refs
        # focal_regions: infer from evidence text if missing
        if not _as_list(d.get('focal_regions')):
            ev_combined = _clean_text(d.get('evidence') or '') + ' ' + _clean_text(d.get('challenge_text') or '')
            inferred = [s for s in REGION_SECTORS if s.replace('_', ' ') in ev_combined.lower() or s in ev_combined]
            # Also infer from evidence refs
            for ref in _as_list(d.get('evidence_refs')):
                rec = _find_catalog_record(catalog, ref)
                sec = _clean_text(rec.get('sector'))
                if sec and sec not in inferred:
                    inferred.append(sec)
            d['focal_regions'] = inferred[:4]
        # challenge_confidence: accept 'priority' or 'confidence', mark as preliminary
        if not d.get('llm_confidence_preliminary'):
            d['llm_confidence_preliminary'] = d.get('challenge_confidence') or d.get('priority') or d.get('confidence') or 0.70
        # Remove old confidence field to avoid confusion
        d.pop('challenge_confidence', None)
        return d
    raw_items = _as_list(_as_dict(obj).get('coarse_challenges'))
    # If LLM returned a flat list at top level (not wrapped in coarse_challenges key)
    if not raw_items and isinstance(obj, list):
        raw_items = obj
    out: List[Dict[str, Any]] = []
    for item in raw_items:
        d = _coerce_challenge_item(_as_dict(item))
        ctype = _clean_text(d.get('challenge_type'))
        if ctype not in CHALLENGE_TYPES:
            continue
        text = ' '.join(_clean_text(d.get('challenge_text')).split())[:220]
        if not text:
            continue
        refs = _project_refs_to_canonical(_as_list(d.get('evidence_refs')), catalog)
        focal_regions = [_clean_text(s) for s in _as_list(d.get('focal_regions')) if _clean_text(s) in REGION_SECTORS]
        focal_objects = [r for r in _project_refs_to_canonical(_as_list(d.get('focal_objects')), catalog) if r.startswith('EO_')]
        if not refs:
            continue
        rec = {
            'challenge_id': _clean_text(d.get('challenge_id')) or _stable_id('CH_', ctype + '|' + text, 8),
            'challenge_text': text,
            'challenge_type': ctype,
            'evidence_refs': _dedup_preserve(refs, max_n=12),
            'focal_regions': _dedup_preserve(focal_regions, max_n=4),
            'focal_objects': _dedup_preserve(focal_objects, max_n=4),
            'llm_confidence_preliminary': round(max(0.0, min(1.0, float(d.get('llm_confidence_preliminary', 0.70)))), 4),
        }
        rec.update(score_scene_challenge_priority(rec, evidence_index))
        out.append(rec)
    out = _dedup_dicts_by_key(out, 'challenge_id')
    out.sort(key=lambda x: (-float(x.get('challenge_priority_score', 0.0)), -float(x.get('challenge_confidence', 0.0)), x.get('challenge_type', ''), x.get('challenge_id', '')))
    for idx, item in enumerate(out, start=1):
        item['challenge_priority_rank'] = idx
    return {
        'coarse_challenges': out,
        'challenge_quality_meta': {'parsed_ok': obj is not None, 'num_challenges': len(out)},
        '_debug_json': dbg or {},
        '_raw': raw[:4000],
    }


def _compute_degradation_impact_score(degradation_type: str, severity: str, location: str) -> float:
    """
    Compute impact score for degradation based on SOTIF principles (Plan C).
    Returns score in [0, 1] range. Threshold 0.1 for inclusion.
    """
    # Base score from severity
    base_score_map = {
        'high': 0.9,
        'medium': 0.6,
        'low': 0.3,
    }
    base_score = base_score_map.get(severity.lower(), 0.3)

    # Location weight
    location_weight_map = {
        'front_center': 1.0,
        'front_left': 0.9,
        'front_right': 0.9,
        'left_adjacent_lane': 0.7,
        'right_adjacent_lane': 0.7,
        'left_roadside': 0.5,
        'right_roadside': 0.5,
        'far_ahead': 0.4,
    }
    location_weight = location_weight_map.get(location.lower(), 0.5)

    # Degradation type weight
    type_weight_map = {
        'glare': 1.0,
        'low_light': 0.9,
        'motion_blur': 0.8,
        'haze': 0.7,
        'low_contrast': 0.6,
        'occlusion': 0.8,
    }
    type_weight = type_weight_map.get(degradation_type.lower(), 0.6)

    return base_score * location_weight * type_weight


def _generate_challenges_from_degradations(w1_norm: Dict[str, Any], evidence_index: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Fallback: Generate challenges directly from degradation evidence (Plan C).
    Used when VLM returns empty challenges but degradations exist.
    """
    challenges = []
    scene = _as_dict(w1_norm.get('scene_understanding'))
    catalog = _as_dict(w1_norm.get('canonical_evidence_catalog'))

    # Map degradation types to challenge types
    degradation_to_challenge_map = {
        'haze': 'object_detail_washout',
        'low_contrast': 'lane_cue_visibility',
        'glare': 'object_detail_washout',
        'low_light': 'vru_low_detail_observability',
        'motion_blur': 'object_detail_washout',
        'occlusion': 'free_space_ambiguity',
    }

    challenge_id_counter = 1
    for region in _as_list(scene.get('ego_centric_regions')):
        region_dict = _as_dict(region)
        sector = _clean_text(region_dict.get('sector'))

        for deg_evidence in _as_list(region_dict.get('degradation_evidence')):
            deg_dict = _as_dict(deg_evidence)
            deg_type = _clean_text(deg_dict.get('type'))
            deg_severity = _clean_text(deg_dict.get('severity'))

            # Compute impact score
            impact_score = _compute_degradation_impact_score(deg_type, deg_severity, sector)

            # Only include if impact > 0.1 (SOTIF threshold)
            if impact_score > 0.1:
                challenge_type = degradation_to_challenge_map.get(deg_type, 'object_detail_washout')

                # Find canonical ref for this region
                evidence_refs = []
                for rec in _as_list(catalog.get('regions')):
                    rec_dict = _as_dict(rec)
                    if _clean_text(rec_dict.get('sector')) == sector:
                        ref = _clean_text(rec_dict.get('canonical_ref'))
                        if ref:
                            evidence_refs.append(ref)
                            break

                challenge = {
                    'challenge_id': f'CH_FALLBACK_{challenge_id_counter:02d}',
                    'challenge_type': challenge_type,
                    'challenge_text': f'{deg_type.capitalize()} ({deg_severity}) in {sector} region',
                    'challenge_priority_score': impact_score,
                    'challenge_confidence': 0.7,  # Medium confidence for fallback
                    'focal_regions': [sector],
                    'focal_objects': [],
                    'evidence_refs': evidence_refs,
                    'priority_rationale': f'SOTIF-based impact score {impact_score:.2f} from {deg_type} degradation',
                    '_fallback_generated': True,
                }
                challenges.append(challenge)
                challenge_id_counter += 1

    return challenges


def run_scene_challenge_discovery(w1_norm: Dict[str, Any], evidence_index: Dict[str, Any], trial_idx: int = 0) -> Tuple[Dict[str, Any], str]:
    compact = {
        'general_scene': _clean_text(_as_dict(w1_norm.get('scene_understanding')).get('general_scene')),
        'compact_w1': _compact_w1_for_v8_2(_as_dict(w1_norm.get('scene_understanding')), _as_dict(w1_norm.get('canonical_evidence_catalog'))),
    }
    prompt = SCENE_CHALLENGE_DISCOVERY_PROMPT_V11 + "\n\nINPUT_JSON=\n" + json.dumps(compact, ensure_ascii=False, indent=2)
    messages = [
        {'role': 'system', 'content': 'Output one strict JSON object only.'},
        {'role': 'user', 'content': [_image_content_item(), {'text': prompt}]},
    ]
    try:
        raw = call_qwen_mm(messages, temperature=0.10, top_p=0.90, max_tokens=1800)
        obj, _err, dbg = parse_json_lenient(raw, stage_name=f'CHALLENGE_DISCOVERY_trial{trial_idx}')
        if obj is None:
            obj = {'coarse_challenges': []}
            dbg['fallback_used'] = False

        # Plan C: If VLM returned empty but degradations exist, generate challenges from degradations
        if not _as_list(obj.get('coarse_challenges')):
            fallback_challenges = _generate_challenges_from_degradations(w1_norm, evidence_index)
            if fallback_challenges:
                obj['coarse_challenges'] = fallback_challenges
                dbg['sotif_fallback_applied'] = True
                dbg['sotif_fallback_count'] = len(fallback_challenges)
                raw += f"\n\n[SOTIF Fallback Applied: Generated {len(fallback_challenges)} challenges from degradation evidence]"

        return normalize_scene_challenges(obj, w1_norm, raw, dbg), raw
    except Exception as e:
        raw = ''
        dbg = {
            'stage': f'CHALLENGE_DISCOVERY_trial{trial_idx}',
            'failure_type': 'api_call_failed',
            'api_error': repr(e),
            'fallback_used': False,
        }
        obj = {'coarse_challenges': []}

        # Plan C: Even on API failure, try to generate from degradations
        fallback_challenges = _generate_challenges_from_degradations(w1_norm, evidence_index)
        if fallback_challenges:
            obj['coarse_challenges'] = fallback_challenges
            dbg['sotif_fallback_applied'] = True
            dbg['sotif_fallback_count'] = len(fallback_challenges)

        return normalize_scene_challenges(obj, w1_norm, raw, dbg), raw


def compute_challenge_confidence_v12(
    challenge: Dict[str, Any],
    all_trials: List[Dict[str, Any]]
) -> Tuple[float, str, Dict[str, float]]:
    """
    Evidence-Based Discrete Confidence Calculation (v12)

    Theoretical Foundation:
    1. Self-Consistency (Wang et al., ICLR 2023):
       Multi-trial consistency estimates epistemic uncertainty
    2. Epistemic-Aleatoric Decomposition (Kendall & Gal, NeurIPS 2017):
       Separates model uncertainty from data uncertainty

    4 Dimensions:
    - Trial consistency (35%): presence_ratio across trials (epistemic)
    - Evidence count (25%): number of supporting evidence refs
    - Evidence severity (25%): challenge_priority_score (aleatoric)
    - Focality (15%): presence of focal objects (grounding quality)

    Returns: (confidence_score, confidence_level, breakdown)
    """
    presence_ratio = float(challenge.get('challenge_presence_ratio', 0.0))
    evidence_count = len(_as_list(challenge.get('evidence_refs', [])))
    severity = float(challenge.get('challenge_priority_score', 0.5))
    has_focal = 1.0 if _as_list(challenge.get('focal_objects')) else 0.0

    # Weighted combination
    score = (0.35 * presence_ratio +
             0.25 * min(evidence_count / 3.0, 1.0) +
             0.25 * severity +
             0.15 * has_focal)

    # Discrete binning to 5 levels
    if score >= 0.85:
        level = "confirmed"
    elif score >= 0.65:
        level = "probable"
    elif score >= 0.45:
        level = "possible"
    elif score >= 0.25:
        level = "weak"
    else:
        level = "uncertain"

    breakdown = {
        'consistency': presence_ratio,
        'evidence_count_normalized': min(evidence_count / 3.0, 1.0),
        'severity': severity,
        'focality': has_focal
    }

    return round(score, 4), level, breakdown


def build_challenge_consensus(trials: List[Dict[str, Any]], w1_norm: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    构建挑战共识

    V13更新: 添加w1_norm参数，用于推断TC到W1的因果链接
    """
    # 收集观察到的W1降质类型
    observed_w1_types = set()
    if w1_norm:
        scene_understanding = _as_dict(w1_norm.get('scene_understanding'))
        observed_w1_types = set(_collect_w1_degradation_types(scene_understanding))

    grouped: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {t: [] for t in CHALLENGE_TYPES}
    for tr in trials:
        trial_id = int(_as_dict(tr).get('trial_id', 0))
        seen = set()
        for ch in _as_list(_as_dict(tr.get('challenge_stage')).get('coarse_challenges')):
            d = _as_dict(ch)
            sig = _challenge_signature(d)
            if not sig or sig in seen:
                continue
            seen.add(sig)
            grouped.setdefault(sig, []).append((trial_id, d))
    full_list: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for ctype, items in grouped.items():
        if not items:
            continue
        trials_present = sorted({tid for tid, _ in items})
        rep = max([d for _, d in items], key=lambda x: (float(x.get('challenge_priority_score', 0.0)), float(x.get('challenge_confidence', 0.0))))
        item = {
            'challenge_id': _clean_text(rep.get('challenge_id')) or _stable_id('CH_', ctype + '|' + _clean_text(rep.get('challenge_text')), 8),
            'challenge_type': ctype,
            'challenge_text': _clean_text(rep.get('challenge_text'))[:220],
            'evidence_refs': _dedup_preserve([r for _, d in items for r in _as_list(_as_dict(d).get('evidence_refs'))], max_n=12),
            'focal_regions': _dedup_preserve([r for _, d in items for r in _as_list(_as_dict(d).get('focal_regions'))], max_n=4),
            'focal_objects': _dedup_preserve([r for _, d in items for r in _as_list(_as_dict(d).get('focal_objects'))], max_n=4),
            'num_trials_present': len(trials_present),
            'challenge_presence_ratio': round(len(trials_present) / max(1, NUM_TRIALS), 4),
            'llm_confidence_preliminary': round(sum(float(_as_dict(d).get('challenge_confidence', 0.0)) for _, d in items) / max(1, len(items)), 4),
            'challenge_priority_score': round(sum(float(_as_dict(d).get('challenge_priority_score', 0.0)) for _, d in items) / max(1, len(items)), 4),
            'priority_rationale': max((_clean_text(_as_dict(d).get('priority_rationale')) for _, d in items), key=len, default=''),
        }
        # v12: Compute evidence-based confidence
        conf_score, conf_level, conf_breakdown = compute_challenge_confidence_v12(item, trials)
        item['challenge_confidence'] = conf_score
        item['confidence_level'] = conf_level
        item['confidence_breakdown'] = conf_breakdown

        # V13: 移除因果链接生成 - 冗余且不用于Student训练
        # 如果Student需要W1→TC的关联，会从训练数据中自动学到统计模式

        full_list.append(item)
        by_id[item['challenge_id']] = item
    full_list.sort(key=lambda x: (-float(x.get('challenge_priority_score', 0.0)), -float(x.get('challenge_presence_ratio', 0.0)), x.get('challenge_type', '')))
    for idx, item in enumerate(full_list, start=1):
        item['challenge_priority_rank'] = idx
    core_list = [x for x in full_list if float(x.get('challenge_presence_ratio', 0.0)) >= TEACHER_CORE_PHRASE_FLOOR
                   and float(x.get('challenge_confidence', 0.0)) >= CHALLENGE_CONFIDENCE_CORE_MIN]
    return {'coarse_challenges_full': full_list, 'coarse_challenges_core': core_list, 'challenge_by_id': by_id}


def _taxonomy_compact_for_reasoning() -> Dict[str, Any]:
    return {
        'pls': PL_DEFS,
        'challenge_type_to_pl': {k: [{'pl_key': pl, 'proposal_role': role} for pl, role in v] for k, v in CHALLENGE_TYPE_TO_PL.items()},
        'pl_slot_priors': PL_SLOT_PRIORS,
        'pl_target_to_allowed': PL_TARGET_TO_ALLOWED,
    }


def _proposal_role_weight(role: str) -> float:
    return 1.0 if _clean_text(role) == 'primary_candidate' else 0.65


def _taxonomy_fit_for_challenge_pl(ctype: str, pl_key: str) -> float:
    mapping = {pl: role for pl, role in CHALLENGE_TYPE_TO_PL.get(ctype, [])}
    role = mapping.get(pl_key)
    if role == 'primary_candidate':
        return 0.95
    if role == 'secondary_candidate':
        return 0.78
    return 0.40


def _evidence_alignment_for_challenge_pl(challenge: Dict[str, Any], pl_key: str) -> float:
    d = _as_dict(challenge)
    regs = {_clean_text(r) for r in _as_list(d.get('focal_regions'))}
    pri = _as_dict(PL_SLOT_PRIORS.get(pl_key))
    preferred_scopes = {_clean_text(s) for s in _as_list(pri.get('preferred_scope_tags')) if _clean_text(s)}
    if regs & preferred_scopes:
        base = 0.92
    elif regs:
        base = 0.72
    else:
        base = 0.60
    ctype = _clean_text(d.get('challenge_type'))
    if ctype == 'lane_cue_visibility' and pl_key == 'PL_lane_boundary_perception_limitation':
        base += 0.05
    if ctype == 'free_space_ambiguity' and pl_key == 'PL_free_space_occupancy_limitation':
        base += 0.05
    if ctype == 'object_detail_washout' and pl_key == 'PL_object_existence_or_identity_limitation':
        base += 0.05
    return round(max(0.0, min(1.0, base)), 4)


def compute_challenge_to_pl_contribution(challenge: Dict[str, Any], pl_key: str, role: str) -> Dict[str, Any]:
    d = _as_dict(challenge)
    role_weight = _proposal_role_weight(role)
    taxonomy_fit = _taxonomy_fit_for_challenge_pl(_clean_text(d.get('challenge_type')), pl_key)
    evidence_alignment = _evidence_alignment_for_challenge_pl(d, pl_key)
    priority = float(d.get('challenge_priority_score', 0.0))
    contribution = round(max(0.0, min(1.0, priority * role_weight * taxonomy_fit * evidence_alignment)), 4)
    return {
        'challenge_id': _clean_text(d.get('challenge_id')),
        'proposal_role': role,
        'proposal_role_weight': round(role_weight, 4),
        'taxonomy_fit_score': taxonomy_fit,
        'evidence_alignment_score': evidence_alignment,
        'challenge_priority_score': round(priority, 4),
        'challenge_to_pl_contribution': contribution,
    }


def _scope_to_oqs_locality(scope: str) -> str:
    scope_clean = _clean_text(scope)
    if scope_clean in ("front_left", "front_center", "front_right"):
        return "near_forward"
    if scope_clean in ("left_adjacent_lane", "right_adjacent_lane"):
        return "adjacent_lane"
    if scope_clean in ("left_roadside", "right_roadside"):
        return "roadside_near"
    if scope_clean == "far_ahead":
        return "far_ahead"
    return "global_scene"


def _oqs_locality_sort_key(locality: str) -> Tuple[int, str]:
    order = {
        "near_forward": 0,
        "adjacent_lane": 1,
        "roadside_near": 2,
        "far_ahead": 3,
        "global_scene": 4,
    }
    loc = _clean_text(locality)
    return order.get(loc, 9), loc


def _bundle_locality_from_regions_and_refs(regions: List[str], refs: List[str], catalog: Dict[str, Any]) -> str:
    counts: Dict[str, int] = {}
    for region in _as_list(regions):
        locality = _scope_to_oqs_locality(region)
        counts[locality] = counts.get(locality, 0) + 1
    for ref in _as_list(refs):
        sector = _clean_text(_find_catalog_record(catalog, ref).get("sector"))
        if not sector:
            continue
        locality = _scope_to_oqs_locality(sector)
        counts[locality] = counts.get(locality, 0) + 1
    if not counts:
        return "global_scene"
    return sorted(counts.items(), key=lambda kv: (-kv[1],) + _oqs_locality_sort_key(kv[0]))[0][0]


def _bundle_immediacy_from_locality(locality: str) -> str:
    locality_clean = _clean_text(locality)
    if locality_clean == "adjacent_lane":
        return "near_forward"
    if locality_clean == "roadside_near":
        return "roadside_near"
    if locality_clean == "far_ahead":
        return "far_ahead"
    if locality_clean == "global_scene":
        return "global_scene"
    return "near_forward"


def _bundle_driving_weight(driving_relevance: str, locality: str) -> float:
    rel = _clean_text(driving_relevance)
    loc = _clean_text(locality)
    if rel == "context_only":
        return 0.0
    if rel == "critical":
        return 0.82 if loc == "far_ahead" else 1.0
    if loc == "far_ahead":
        return 0.58
    if loc == "global_scene":
        return 0.48
    return 0.74


def _collect_bundle_object_records(refs: List[str], catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for ref in _as_list(refs):
        rec = _find_catalog_record(catalog, ref)
        if rec and _clean_text(rec.get("obj_id")):
            records.append(rec)
    return records


def _extend_bundle_refs_from_regions(regions: List[str], refs: List[str], catalog: Dict[str, Any]) -> List[str]:
    expanded = list(_as_list(refs))
    region_set = {_clean_text(r) for r in _as_list(regions) if _clean_text(r) in REGION_SECTORS}
    for rec in _as_list(catalog.get("regions")):
        d = _as_dict(rec)
        sector = _clean_text(d.get("sector"))
        if sector not in region_set:
            continue
        if _as_list(d.get("top_degradation")) or _clean_text(d.get("clarity_level")) in ("degraded", "ambiguous"):
            expanded.append(_clean_text(d.get("canonical_ref")))
    for rec in _as_list(catalog.get("notes")):
        d = _as_dict(rec)
        sector = _clean_text(d.get("sector"))
        if sector not in region_set:
            continue
        note_type = _clean_text(d.get("note_type"))
        note_blob = _clean_text(d.get("note")).lower()
        if note_type == "degradation_evidence" or any(
            kw in note_blob for kw in ("haze", "glare", "contrast", "occlu", "screen", "block", "closure", "blur", "artifact")
        ):
            expanded.append(_clean_text(d.get("canonical_ref")))
    return _dedup_preserve([r for r in expanded if _is_canonical_ref(r)], max_n=16)


def _infer_bundle_entity_class(challenge: Dict[str, Any], refs: List[str], catalog: Dict[str, Any]) -> str:
    challenge_text = _clean_text(_as_dict(challenge).get("challenge_text")).lower()
    object_records = _collect_bundle_object_records(refs, catalog)
    labels = [_clean_text(rec.get("label") or rec.get("open_set_label")).lower() for rec in object_records]
    categories = [_clean_text(rec.get("category")).lower() for rec in object_records]
    appearances = [_clean_text(rec.get("appearance")).lower() for rec in object_records]
    bundle_blob = " ".join([challenge_text] + labels + categories + appearances)

    if any(kw in bundle_blob for kw in ("route display", "destination display", "display", "screen", "advert", "billboard", "background text")):
        return "context_display_or_background"
    if any(cat == "traffic_control" for cat in categories) or any(
        kw in bundle_blob for kw in ("traffic sign", "traffic light", "regulatory sign", "arrow marking", "crosswalk", "road closure sign")
    ):
        return "traffic_control"
    if any(lbl in ("cone", "barrier", "bollard") for lbl in labels) or any(
        kw in bundle_blob for kw in ("cone", "barrier", "workzone", "construction", "lane closure", "road closure")
    ):
        return "cone_barrier_workzone"
    if any(cat == "vru" for cat in categories) or any(kw in bundle_blob for kw in ("pedestrian", "cyclist", "motorcyclist", "vru")):
        return "vru"
    if any(cat == "vehicle" for cat in categories) or any(kw in bundle_blob for kw in ("car", "truck", "bus", "vehicle")):
        return "vehicle"
    if any(cat == "lane_road" for cat in categories):
        if any(lbl in ("lane_marking", "intersection_marking") for lbl in labels) or "lane" in bundle_blob:
            return "lane_cue"
        return "drivable_corridor_marker"
    if any(cat in ("static_obstacle", "open_set") for cat in categories) or any(
        kw in bundle_blob for kw in ("obstacle", "debris", "blocked object", "unknown object")
    ):
        return "open_set_obstacle"
    ctype = _clean_text(_as_dict(challenge).get("challenge_type"))
    if ctype == "lane_cue_visibility":
        return "lane_cue"
    if ctype in ("drivable_boundary_ambiguity", "topology_cue_ambiguity"):
        return "drivable_corridor_marker"
    if ctype == "traffic_control_discernibility":
        return "traffic_control"
    if ctype == "vru_low_detail_observability":
        return "vru"
    if ctype == "object_detail_washout":
        return "vehicle"
    return "open_set_obstacle"


def _extract_bundle_raw_degradations(refs: List[str], catalog: Dict[str, Any]) -> List[str]:
    raw_types: Dict[str, int] = {}
    for ref in _as_list(refs):
        rec = _find_catalog_record(catalog, ref)
        if not rec:
            continue
        for deg in _as_list(_as_dict(rec).get("top_degradation")):
            deg_clean = _clean_text(deg)
            if deg_clean:
                raw_types[deg_clean] = raw_types.get(deg_clean, 0) + 2
        blob = _ref_blob_text(rec)
        for deg_type in DEGRADATION_TO_MECHS:
            if deg_type.replace("_", " ") in blob or deg_type in blob:
                raw_types[deg_type] = raw_types.get(deg_type, 0) + 1
        if any(kw in blob for kw in ("occlusion", "occluded", "obscured", "blocked", "screened", "screening")):
            raw_types["occlusion"] = raw_types.get("occlusion", 0) + 1
        if any(kw in blob for kw in ("washed out", "washed-out", "faint", "weak", "worn", "low contrast", "low_contrast")):
            raw_types["low_contrast"] = raw_types.get("low_contrast", 0) + 1
        if "glare" in blob or "backlight" in blob:
            raw_types["glare"] = raw_types.get("glare", 0) + 1
        if any(kw in blob for kw in ("low light", "dark", "dim", "night")):
            raw_types["low_light"] = raw_types.get("low_light", 0) + 1
    return [k for k, _ in sorted(raw_types.items(), key=lambda kv: (-kv[1], kv[0]))][:4]


def _collect_bundle_mechanism_whitelist(challenge: Dict[str, Any], refs: List[str], catalog: Dict[str, Any], raw_degradations: List[str]) -> List[str]:
    whitelist: List[str] = []
    for deg_type in _as_list(raw_degradations):
        whitelist.extend(_as_list(DEGRADATION_TO_MECHS.get(_clean_text(deg_type))))
    for ref in _as_list(refs):
        rec = _find_catalog_record(catalog, ref)
        if not rec:
            continue
        blob = _ref_blob_text(rec)
        if any(kw in blob for kw in ("barrier", "guardrail", "cone", "bollard")):
            if any(kw in blob for kw in ("occlusion", "occluded", "blocked", "closure", "obstruction")):
                whitelist.append("partial_occlusion")
            if any(kw in blob for kw in ("screen", "screening")):
                whitelist.append("roadside_screening")
        if any(kw in blob for kw in ("intersection", "junction", "merge", "split", "detour", "chevron", "lane shift", "road closure", "workzone")):
            whitelist.append("topology_complexity")
        if any(kw in blob for kw in ("lane_marking", "road edge", "lane marking")) and any(
            kw in blob for kw in ("weak", "faint", "worn", "obscured", "ambiguous")
        ):
            whitelist.append("lane_cue_weakness")
    return _dedup_preserve([m for m in whitelist if m in MECHANISM_TAGS], max_n=6)


def _infer_bundle_driving_relevance(
    challenge: Dict[str, Any],
    refs: List[str],
    catalog: Dict[str, Any],
    entity_class: str,
    locality: str,
    raw_degradations: List[str],
) -> str:
    ctype = _clean_text(_as_dict(challenge).get("challenge_type"))
    object_records = _collect_bundle_object_records(refs, catalog)
    relevance_hints = [_clean_text(rec.get("relevance_hint")) for rec in object_records if _clean_text(rec.get("relevance_hint"))]
    has_non_context = any(hint and hint != "context_only" for hint in relevance_hints)
    all_context = bool(relevance_hints) and all(hint == "context_only" for hint in relevance_hints)

    if entity_class == "context_display_or_background":
        return "context_only"
    if all_context and ctype == "object_detail_washout":
        return "context_only"
    if ctype in ("drivable_boundary_ambiguity", "free_space_ambiguity") and locality in ("near_forward", "adjacent_lane", "roadside_near"):
        return "critical"
    if ctype == "lane_cue_visibility" and locality in ("near_forward", "adjacent_lane"):
        return "critical"
    if ctype == "vru_low_detail_observability":
        return "critical" if locality != "far_ahead" else "supportive"
    if ctype == "traffic_control_discernibility":
        if locality in ("near_forward", "roadside_near") and entity_class != "context_display_or_background":
            return "critical"
        return "supportive"
    if locality == "far_ahead" and set(_as_list(raw_degradations)).issubset({"haze", "low_contrast", "glare", "low_light"}):
        return "supportive"
    if has_non_context and locality in ("near_forward", "adjacent_lane", "roadside_near"):
        return "critical"
    if all_context:
        return "context_only"
    return "supportive"


def _score_bundle_operational_questions(
    challenge: Dict[str, Any],
    entity_class: str,
    locality: str,
    driving_relevance: str,
    mechanism_whitelist: List[str],
) -> Dict[str, float]:
    ctype = _clean_text(_as_dict(challenge).get("challenge_type"))
    scores = {q: 0.0 for q in OPERATIONAL_QUESTION_TYPES}
    challenge_priors = {
        "lane_cue_visibility": {"boundary": 1.0, "topology": 0.35, "observability": 0.20},
        "object_detail_washout": {"existence_identity": 1.0, "recognition": 0.40, "observability": 0.25},
        "traffic_control_discernibility": {"recognition": 1.0, "topology": 0.35, "existence_identity": 0.20},
        "vru_low_detail_observability": {"observability": 1.0, "existence_identity": 0.55, "occupancy": 0.20},
        "free_space_ambiguity": {"occupancy": 1.0, "boundary": 0.65, "existence_identity": 0.20},
        "drivable_boundary_ambiguity": {"boundary": 1.0, "occupancy": 0.70, "existence_identity": 0.20},
        "topology_cue_ambiguity": {"topology": 1.0, "boundary": 0.40, "recognition": 0.25},
    }
    entity_priors = {
        "lane_cue": {"boundary": 0.80, "topology": 0.35},
        "drivable_corridor_marker": {"boundary": 0.75, "topology": 0.40},
        "cone_barrier_workzone": {"boundary": 0.78, "occupancy": 0.75, "recognition": 0.20},
        "traffic_control": {"recognition": 0.82, "topology": 0.20},
        "vehicle": {"existence_identity": 0.82, "occupancy": 0.20, "observability": 0.20},
        "vru": {"observability": 0.90, "existence_identity": 0.55},
        "open_set_obstacle": {"occupancy": 0.60, "existence_identity": 0.55, "observability": 0.20},
        "context_display_or_background": {"recognition": 0.55, "observability": 0.15},
    }
    for question, delta in _as_dict(challenge_priors.get(ctype)).items():
        scores[question] += float(delta)
    for question, delta in _as_dict(entity_priors.get(entity_class)).items():
        scores[question] += float(delta)
    if locality == "far_ahead":
        scores["topology"] += 0.12
        scores["recognition"] += 0.08
        scores["boundary"] -= 0.18
        scores["occupancy"] -= 0.25
    elif locality in ("near_forward", "adjacent_lane"):
        scores["boundary"] += 0.12
        scores["occupancy"] += 0.12
        scores["existence_identity"] += 0.08
        scores["observability"] += 0.08
    elif locality == "roadside_near":
        scores["recognition"] += 0.05
        scores["observability"] += 0.12
    for mech in _as_list(mechanism_whitelist):
        if mech in ("partial_occlusion", "roadside_screening"):
            scores["boundary"] += 0.20
            scores["occupancy"] += 0.20
            scores["observability"] += 0.15
        if mech == "lane_cue_weakness":
            scores["boundary"] += 0.25
            scores["topology"] += 0.18
        if mech == "haze_visibility":
            scores["recognition"] += 0.18
            scores["topology"] += 0.18
            scores["observability"] += 0.08
        if mech == "low_contrast":
            scores["recognition"] += 0.12
            scores["existence_identity"] += 0.12
            scores["boundary"] += 0.08
        if mech == "topology_complexity":
            scores["topology"] += 0.28
            scores["boundary"] += 0.08
    if driving_relevance == "context_only":
        scores["boundary"] -= 0.55
        scores["occupancy"] -= 0.55
        scores["topology"] -= 0.40
        scores["existence_identity"] -= 0.20
        scores["observability"] -= 0.10
        scores["recognition"] += 0.10
    return {k: round(max(0.0, v), 4) for k, v in scores.items()}


def _bundle_has_structural_topology_support(bundle: Dict[str, Any]) -> bool:
    entity_class = _clean_text(bundle.get("focal_entity_class"))
    mechanisms = {
        _clean_text(m)
        for m in _as_list(bundle.get("mechanism_whitelist"))
        if _clean_text(m)
    }
    ref_count = len(_as_list(bundle.get("evidence_refs")))
    if "topology_complexity" in mechanisms or "lane_cue_weakness" in mechanisms:
        return True
    if entity_class in ("lane_cue", "drivable_corridor_marker") and ref_count >= 2:
        return True
    if entity_class == "cone_barrier_workzone" and ref_count >= 2 and any(
        mech in mechanisms for mech in ("partial_occlusion", "roadside_screening")
    ):
        return True
    return False


def _is_weak_far_field_bundle(bundle: Dict[str, Any]) -> bool:
    locality = _clean_text(bundle.get("locality"))
    driving_relevance = _clean_text(bundle.get("driving_relevance_hint"))
    entity_class = _clean_text(bundle.get("focal_entity_class"))
    mechanisms = {
        _clean_text(m)
        for m in _as_list(bundle.get("mechanism_whitelist"))
        if _clean_text(m)
    }
    if locality != "far_ahead" or driving_relevance == "critical":
        return False
    if entity_class in ("traffic_control", "cone_barrier_workzone"):
        return False
    if not mechanisms:
        return True
    weak_far_field_mechanisms = {"haze_visibility", "low_contrast", "glare_backlight", "low_light"}
    return mechanisms.issubset(weak_far_field_mechanisms) and not _bundle_has_structural_topology_support(bundle)


def _question_has_independent_bundle_support(bundle: Dict[str, Any], question: str) -> bool:
    entity_class = _clean_text(bundle.get("focal_entity_class"))
    locality = _clean_text(bundle.get("locality"))
    driving_relevance = _clean_text(bundle.get("driving_relevance_hint"))
    mechanisms = {
        _clean_text(m)
        for m in _as_list(bundle.get("mechanism_whitelist"))
        if _clean_text(m)
    }
    raw_degradations = {
        _clean_text(d)
        for d in _as_list(bundle.get("dominant_degradations"))
        if _clean_text(d)
    }
    ref_count = len(_as_list(bundle.get("evidence_refs")))
    focal_object_count = len(_as_list(bundle.get("focal_objects")))

    if driving_relevance == "context_only":
        return question == "recognition" and entity_class == "context_display_or_background"
    if question == "boundary":
        return entity_class in ("lane_cue", "drivable_corridor_marker", "cone_barrier_workzone", "open_set_obstacle") and (
            locality in ("near_forward", "adjacent_lane", "roadside_near") or
            "lane_cue_weakness" in mechanisms or
            _bundle_has_structural_topology_support(bundle)
        )
    if question == "occupancy":
        return entity_class in ("cone_barrier_workzone", "vehicle", "open_set_obstacle", "vru") and (
            locality in ("near_forward", "adjacent_lane", "roadside_near") or
            any(mech in mechanisms for mech in ("partial_occlusion", "roadside_screening"))
        )
    if question == "recognition":
        return entity_class in ("traffic_control", "cone_barrier_workzone", "context_display_or_background")
    if question == "existence_identity":
        return entity_class in ("vehicle", "vru", "open_set_obstacle") and (
            focal_object_count >= 1 or
            ref_count >= 2 or
            bool(raw_degradations.intersection({"occlusion", "low_contrast", "compression"}))
        )
    if question == "topology":
        return _bundle_has_structural_topology_support(bundle)
    if question == "observability":
        return entity_class in ("vru", "vehicle", "open_set_obstacle") and (
            focal_object_count >= 1 or
            any(mech in mechanisms for mech in ("partial_occlusion", "roadside_screening", "haze_visibility", "low_contrast"))
        )
    return False


def _select_operational_questions(bundle: Dict[str, Any], question_scores: Dict[str, float]) -> Dict[str, Any]:
    sorted_questions = sorted(
        OPERATIONAL_QUESTION_TYPES,
        key=lambda q: (-float(question_scores.get(q, 0.0)), q),
    )
    if not sorted_questions:
        return {
            "primary_operational_question": "observability",
            "secondary_operational_questions": [],
            "excluded_questions": [q for q in OPERATIONAL_QUESTION_TYPES if q != "observability"],
            "priority_rationale": "defaulted to observability because no controlled question cleared support.",
            "question_confidence": 0.0,
        }
    supported_questions = [
        q for q in sorted_questions
        if _question_has_independent_bundle_support(bundle, q)
    ]
    primary_question = supported_questions[0] if supported_questions else sorted_questions[0]
    primary_score = float(question_scores.get(primary_question, 0.0))
    if _clean_text(bundle.get("driving_relevance_hint")) == "context_only" and _clean_text(bundle.get("focal_entity_class")) == "context_display_or_background":
        primary_question = "recognition"
        primary_score = float(question_scores.get(primary_question, primary_score))
    secondary_questions: List[str] = []
    weak_far_field_bundle = _is_weak_far_field_bundle(bundle)
    for question in supported_questions[1:]:
        score = float(question_scores.get(question, 0.0))
        if score < 0.55:
            continue
        if primary_score - score > 0.45:
            continue
        if weak_far_field_bundle:
            continue
        secondary_questions.append(question)
        if len(secondary_questions) >= 2:
            break
    excluded_questions = [q for q in OPERATIONAL_QUESTION_TYPES if q not in [primary_question] + secondary_questions]
    if _clean_text(bundle.get("driving_relevance_hint")) == "context_only":
        for forced_exclusion in ("boundary", "occupancy", "topology"):
            if forced_exclusion not in excluded_questions and forced_exclusion != primary_question:
                excluded_questions.append(forced_exclusion)
        secondary_questions = []
    confidence = _clip01(primary_score / 2.0)
    if not _question_has_independent_bundle_support(bundle, primary_question):
        confidence *= 0.55
    if weak_far_field_bundle:
        confidence = min(confidence, 0.28)
    rationale = (
        f"{primary_question} selected for {bundle.get('focal_entity_class')} at {bundle.get('locality')} "
        f"with relevance {bundle.get('driving_relevance_hint')}."
    )
    return {
        "primary_operational_question": primary_question,
        "secondary_operational_questions": secondary_questions,
        "excluded_questions": _dedup_preserve(excluded_questions, max_n=len(OPERATIONAL_QUESTION_TYPES)),
        "priority_rationale": rationale[:220],
        "question_confidence": round(confidence, 4),
    }


def _primary_pl_for_operational_question(
    question: str,
    entity_class: str,
    driving_relevance: str,
    locality: str,
) -> str:
    q = _clean_text(question)
    entity = _clean_text(entity_class)
    relevance = _clean_text(driving_relevance)
    loc = _clean_text(locality)
    if relevance == "context_only":
        return ""
    if q == "boundary":
        if entity == "lane_cue":
            return "PL_lane_boundary_perception_limitation"
        return "PL_drivable_area_boundary_limitation"
    if q == "occupancy":
        return "PL_free_space_occupancy_limitation"
    if q == "recognition":
        if entity in ("traffic_control", "cone_barrier_workzone"):
            return "PL_traffic_control_recognition_limitation"
        if entity == "context_display_or_background":
            return ""
        return "PL_object_existence_or_identity_limitation"
    if q == "existence_identity":
        if entity == "context_display_or_background":
            return ""
        return "PL_object_existence_or_identity_limitation"
    if q == "topology":
        return "PL_lane_topology_inference_limitation"
    if q == "observability":
        if entity == "vru":
            return "PL_vru_observability_limitation"
        if entity in ("vehicle", "open_set_obstacle") and loc != "global_scene":
            return "PL_object_existence_or_identity_limitation"
    return ""


def _pl_entity_match_score(pl_key: str, entity_class: str) -> float:
    entity = _clean_text(entity_class)
    hard_matches = {
        "PL_lane_boundary_perception_limitation": {"lane_cue"},
        "PL_drivable_area_boundary_limitation": {"drivable_corridor_marker", "cone_barrier_workzone", "open_set_obstacle"},
        "PL_vru_observability_limitation": {"vru"},
        "PL_traffic_control_recognition_limitation": {"traffic_control", "cone_barrier_workzone"},
        "PL_object_existence_or_identity_limitation": {"vehicle", "vru", "open_set_obstacle"},
        "PL_lane_topology_inference_limitation": {"lane_cue", "drivable_corridor_marker", "cone_barrier_workzone", "traffic_control"},
        "PL_free_space_occupancy_limitation": {"cone_barrier_workzone", "open_set_obstacle", "vehicle"},
    }
    soft_matches = {
        "PL_object_existence_or_identity_limitation": {"traffic_control"},
        "PL_drivable_area_boundary_limitation": {"lane_cue"},
        "PL_lane_topology_inference_limitation": {"vehicle"},
    }
    if entity in hard_matches.get(pl_key, set()):
        return 1.0
    if entity in soft_matches.get(pl_key, set()):
        return 0.65
    if entity == "context_display_or_background":
        return 0.0
    return 0.35


def _pl_locality_match_score(pl_key: str, locality: str) -> float:
    loc = _clean_text(locality)
    preferred_scopes = [_clean_text(x) for x in _as_list(_as_dict(PL_SLOT_PRIORS.get(pl_key)).get("preferred_scope_tags"))]
    preferred_localities = {_scope_to_oqs_locality(scope) for scope in preferred_scopes}
    if loc in preferred_localities:
        return 1.0
    if loc == "far_ahead" and pl_key in ("PL_lane_topology_inference_limitation", "PL_traffic_control_recognition_limitation"):
        return 0.95
    if loc in ("near_forward", "adjacent_lane") and pl_key in (
        "PL_drivable_area_boundary_limitation",
        "PL_free_space_occupancy_limitation",
        "PL_lane_boundary_perception_limitation",
    ):
        return 0.90
    if loc == "roadside_near" and pl_key in ("PL_vru_observability_limitation", "PL_traffic_control_recognition_limitation"):
        return 0.88
    return 0.45


def _bundle_independent_support(bundle: Dict[str, Any]) -> bool:
    return bool(
        len(_as_list(bundle.get("evidence_refs"))) >= 2 or
        len(_as_list(bundle.get("dominant_degradations"))) >= 1 or
        len(_as_list(bundle.get("focal_objects"))) >= 1
    )


def _bundle_primary_scope(bundle: Dict[str, Any], pl_key: str) -> str:
    focal_regions = [_clean_text(x) for x in _as_list(bundle.get("focal_regions")) if _clean_text(x) in SCOPE_TAGS]
    preferred_scopes = [_clean_text(x) for x in _as_list(_as_dict(PL_SLOT_PRIORS.get(pl_key)).get("preferred_scope_tags")) if _clean_text(x) in SCOPE_TAGS]
    for scope in preferred_scopes:
        if scope in focal_regions:
            return scope
    if focal_regions:
        return focal_regions[0]
    locality_defaults = {
        "near_forward": "front_center",
        "adjacent_lane": "right_adjacent_lane",
        "roadside_near": "right_roadside",
        "far_ahead": "far_ahead",
        "global_scene": "global_scene",
    }
    default_scope = locality_defaults.get(_clean_text(bundle.get("locality")), "")
    if default_scope in SCOPE_TAGS:
        return default_scope
    return preferred_scopes[0] if preferred_scopes else ""


def _select_supported_mechanisms_for_pl(pl_key: str, mechanism_whitelist: List[str]) -> Tuple[List[str], List[str], str]:
    priors = _as_dict(PL_SLOT_PRIORS.get(pl_key))
    allowed = {_clean_text(x) for x in _as_list(_as_dict(PL_TARGET_TO_ALLOWED.get(pl_key)).get("mechanism_tags")) if _clean_text(x)}
    whitelist = [_clean_text(x) for x in _as_list(mechanism_whitelist) if _clean_text(x) in allowed]
    primary_pref = [_clean_text(x) for x in _as_list(priors.get("primary_mechanism_tags")) if _clean_text(x) in whitelist]
    secondary_pref = [
        _clean_text(x) for x in _as_list(priors.get("secondary_mechanism_tags"))
        if _clean_text(x) in whitelist and _clean_text(x) not in primary_pref
    ]
    supported = _dedup_preserve(primary_pref + secondary_pref + whitelist, max_n=2)
    rejected = _dedup_preserve([
        _clean_text(x) for x in _as_list(priors.get("primary_mechanism_tags")) + _as_list(priors.get("secondary_mechanism_tags"))
        if _clean_text(x) in allowed and _clean_text(x) not in whitelist
    ], max_n=4)
    rationale = (
        f"selected from bundle whitelist={_dedup_preserve(whitelist, max_n=6)}; "
        f"priors only reordered allowed evidence-grounded mechanisms."
    )
    return supported, rejected, rationale[:220]


def _build_oqs_bundle_from_challenge(challenge: Dict[str, Any], catalog: Dict[str, Any]) -> Dict[str, Any]:
    challenge_dict = _as_dict(challenge)
    seed_refs = _project_refs_to_canonical(_as_list(challenge_dict.get("evidence_refs")), catalog)
    focal_objects = [r for r in _project_refs_to_canonical(_as_list(challenge_dict.get("focal_objects")), catalog) if r.startswith("EO_")]
    focal_regions = [_clean_text(r) for r in _as_list(challenge_dict.get("focal_regions")) if _clean_text(r) in REGION_SECTORS]
    evidence_refs = _extend_bundle_refs_from_regions(focal_regions, seed_refs + focal_objects, catalog)
    locality = _bundle_locality_from_regions_and_refs(focal_regions, evidence_refs, catalog)
    entity_class = _infer_bundle_entity_class(challenge_dict, evidence_refs, catalog)
    dominant_degradations = _extract_bundle_raw_degradations(evidence_refs, catalog)
    mechanism_whitelist = _collect_bundle_mechanism_whitelist(challenge_dict, evidence_refs, catalog, dominant_degradations)
    driving_relevance = _infer_bundle_driving_relevance(
        challenge_dict,
        evidence_refs,
        catalog,
        entity_class,
        locality,
        dominant_degradations,
    )
    bundle = {
        "bundle_id": _stable_id("BND_", "|".join([
            _clean_text(challenge_dict.get("challenge_id")),
            _clean_text(challenge_dict.get("challenge_type")),
            locality,
            entity_class,
        ]), 8),
        "source_challenge_id": _clean_text(challenge_dict.get("challenge_id")),
        "challenge_type": _clean_text(challenge_dict.get("challenge_type")),
        "focal_regions": _dedup_preserve(focal_regions, max_n=4),
        "focal_objects": _dedup_preserve([r for r in focal_objects if r in evidence_refs], max_n=4),
        "evidence_refs": _dedup_preserve(evidence_refs, max_n=12),
        "dominant_degradations": _dedup_preserve(dominant_degradations, max_n=4),
        "locality": locality if locality in OQS_LOCALITY_LEVELS else "global_scene",
        "driving_relevance_hint": driving_relevance if driving_relevance in OQS_DRIVING_RELEVANCE_LEVELS else "supportive",
        "focal_entity_class": entity_class if entity_class in OQS_FOCAL_ENTITY_CLASSES else "open_set_obstacle",
        "mechanism_whitelist": mechanism_whitelist,
        "bundle_summary": (
            f"{_clean_text(challenge_dict.get('challenge_text'))[:120]} | "
            f"entity={entity_class} locality={locality} relevance={driving_relevance}"
        )[:220],
    }
    question_scores = _score_bundle_operational_questions(
        challenge_dict,
        bundle["focal_entity_class"],
        bundle["locality"],
        bundle["driving_relevance_hint"],
        bundle["mechanism_whitelist"],
    )
    bundle["question_support_scores"] = question_scores
    bundle.update(_select_operational_questions(bundle, question_scores))
    return bundle


def build_operational_question_stack(w1_norm: Dict[str, Any], challenge_consensus: Dict[str, Any]) -> Dict[str, Any]:
    catalog = _as_dict(w1_norm.get("canonical_evidence_catalog"))
    challenge_list = _as_list(challenge_consensus.get("coarse_challenges_full"))
    bundles = [_build_oqs_bundle_from_challenge(_as_dict(ch), catalog) for ch in challenge_list]
    bundle_by_id = {_clean_text(bundle.get("bundle_id")): bundle for bundle in bundles if _clean_text(bundle.get("bundle_id"))}
    challenge_to_bundle = {
        _clean_text(bundle.get("source_challenge_id")): _clean_text(bundle.get("bundle_id"))
        for bundle in bundles
        if _clean_text(bundle.get("source_challenge_id")) and _clean_text(bundle.get("bundle_id"))
    }
    return {
        "oqs_bundles": bundles,
        "bundle_by_id": bundle_by_id,
        "challenge_to_bundle": challenge_to_bundle,
        "pl_to_bundle_ids": {},
        "summary": {},
    }




def normalize_pl_hypotheses(obj: Optional[Dict[str, Any]], challenge_stage: Dict[str, Any], w1_norm: Dict[str, Any], raw: str = '', dbg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    challenge_lookup = {_clean_text(_as_dict(x).get('challenge_id')): _as_dict(x) for x in _as_list(_as_dict(challenge_stage).get('coarse_challenges'))}
    all_challenge_ids: List[str] = []
    # --- v11: Strict Paper Mode - 绂佹鑷姩鎸傚叏閮?challenge ---
    raw_hyps = _as_list(_as_dict(obj).get('pl_hypotheses'))
    if not raw_hyps and isinstance(obj, dict):
        # Try to detect flat format: {"PL_xxx": score, ...}
        flat_candidates: Dict[str, float] = {}
        if flat_candidates:
            # v11: Strict妯″紡涓嶈嚜鍔ㄨˉ鍏紝Dev妯″紡淇濈暀鍘熸湁閫昏緫
            if STRICT_PAPER_MODE:
                raw_hyps = []
                for pl_key, score in flat_candidates.items():
                    if float(score) > 0.0:
                        raw_hyps.append({
                            'pl_key': pl_key,
                            'supported_by_challenges': [],  # 绌哄垪琛紝涓嶈嚜鍔ㄦ寕鍏ㄩ儴
                            'proposal_role': 'needs_human_anchor',
                            'pl_support_score': float(score),
                            'proposal_notes': 'flat format detected, needs evidence grounding',
                            'strict_mode_flag': 'missing_challenge_support',
                        })
            elif False:
                raw_hyps = []
                for pl_key, score in flat_candidates.items():
                    if float(score) > 0.0:
                        raw_hyps.append({
                            'pl_key': pl_key,
                            'supported_by_challenges': all_challenge_ids,
                            'proposal_role': 'primary_candidate',
                            'pl_support_score': float(score),
                            'proposal_notes': 'auto-recovered from flat score format',
                        })
            else:
                # 榛樿琛屼负锛堝吋瀹规ā寮忥級
                raw_hyps = []
                for pl_key, score in flat_candidates.items():
                    if float(score) > 0.0:
                        raw_hyps.append({
                            'pl_key': pl_key,
                            'supported_by_challenges': all_challenge_ids,
                            'proposal_role': 'primary_candidate',
                            'pl_support_score': float(score),
                            'proposal_notes': 'auto-recovered from flat score format',
                        })
        # Also try nested under different keys
        if not raw_hyps:
            for key in ('hypotheses', 'pl_hypothesis', 'results', 'output'):
                if _as_list(obj.get(key)):
                    raw_hyps = _as_list(obj.get(key))
                    break
    # v11: Strict妯″紡涓嬩笉浣跨敤heuristic fallback
    if not raw_hyps and all_challenge_ids:
        if STRICT_PAPER_MODE:
            # Strict妯″紡锛氳繑鍥炵┖缁撴灉锛屾爣璁颁负闇€瑕佷汉宸ュ鏍?
            pass  # raw_hyps淇濇寔涓虹┖
        elif False:
            raw_hyps = _heuristic_pl_hypotheses_v10(_as_list(_as_dict(challenge_stage).get('coarse_challenges')))
        else:
            # 榛樿琛屼负
            raw_hyps = _heuristic_pl_hypotheses_v10(_as_list(_as_dict(challenge_stage).get('coarse_challenges')))
    out: List[Dict[str, Any]] = []
    for item in raw_hyps:
        d = _as_dict(item)
        pl_key = _clean_text(d.get('pl_key'))
        if pl_key not in PL_DEFS:
            continue
        # v11: ch_ids澶勭悊 - Strict妯″紡涓嶈嚜鍔╢allback
        raw_ch_ids = [_clean_text(cid) for cid in _as_list(d.get('supported_by_challenges')) if _clean_text(cid) in challenge_lookup]
        if STRICT_PAPER_MODE and not raw_ch_ids:
            pass
        if not raw_ch_ids:
            if STRICT_PAPER_MODE:
                # Strict妯″紡锛氭爣璁颁负闇€瑕佷汉宸ュ鏍革紝浣嗕繚鐣欒PL
                d['strict_mode_flag'] = 'empty_challenge_support'
                d['proposal_role'] = 'needs_human_anchor'
                raw_ch_ids = []  # 淇濇寔涓虹┖
            elif False:
                # Dev妯″紡锛歠allback鍒板墠4涓猚hallenge
                raw_ch_ids = all_challenge_ids[:4]
            else:
                # 榛樿琛屼负
                raw_ch_ids = all_challenge_ids[:4]
        if False and not raw_ch_ids:
            continue  # 闈濻trict妯″紡涓嬶紝娌℃湁challenge灏辫烦杩?
        ch_ids = raw_ch_ids
        contribs: List[Dict[str, Any]] = []
        # v11: 鍙湁褰撴湁challenge鏃舵墠璁＄畻contributions
        if ch_ids:
            for cid in ch_ids:
                # v11 BUGFIX: Lookup role from taxonomy first, not default to secondary
                challenge_obj = challenge_lookup.get(cid, {})
                challenge_type = _clean_text(challenge_obj.get('challenge_type'))

                # Get taxonomy-defined role for this challenge_type -> pl_key mapping
                taxonomy_role = 'secondary_candidate'  # fallback
                for pl_candidate, candidate_role in CHALLENGE_TYPE_TO_PL.get(challenge_type, []):
                    if pl_candidate == pl_key:
                        taxonomy_role = candidate_role
                        break

                # Check if there's an explicit role in challenge_to_pl_contributions
                role = taxonomy_role
                for rel in _as_list(d.get('challenge_to_pl_contributions')):
                    if _clean_text(_as_dict(rel).get('challenge_id')) == cid:
                        explicit_role = _clean_text(_as_dict(rel).get('proposal_role'))
                        if explicit_role:
                            role = explicit_role
                        break

                # Infer role from proposal_role field on the hypothesis itself (highest priority)
                if _clean_text(d.get('proposal_role')) == 'primary_candidate':
                    role = 'primary_candidate'

                contribs.append(compute_challenge_to_pl_contribution(challenge_lookup[cid], pl_key, role))
        pl_support = round(float(d.get('pl_support_score', 0.0)) or sum(float(_as_dict(c).get('challenge_to_pl_contribution', 0.0)) for c in contribs), 4)
        role_label = 'primary_candidate' if any(_clean_text(_as_dict(c).get('proposal_role')) == 'primary_candidate' for c in contribs) else 'secondary_candidate'
        # v11: 淇濈暀strict_mode_flag
        result_item = {
            'pl_key': pl_key,
            'supported_by_challenges': ch_ids,
            'challenge_to_pl_contributions': contribs,
            'pl_support_score': pl_support,
            'proposal_role': role_label,
            'proposal_notes': _clean_text(d.get('proposal_notes'))[:180],
        }
        if d.get('strict_mode_flag'):
            result_item['strict_mode_flag'] = d['strict_mode_flag']
        out.append(result_item)
    out = _dedup_dicts_by_key(out, 'pl_key')
    out.sort(key=lambda x: (-float(x.get('pl_support_score', 0.0)), x.get('pl_key', '')))
    for idx, item in enumerate(out, start=1):
        item['pl_priority_rank'] = idx
    return {
        'pl_hypotheses': out,
        'pl_hypothesis_quality_meta': {'parsed_ok': obj is not None, 'num_pl_hypotheses': len(out)},
        '_debug_json': dbg or {},
        '_raw': raw[:4000],
    }


def run_pl_hypothesis_reasoning(w1_norm: Dict[str, Any], challenge_stage: Dict[str, Any], trial_idx: int = 0) -> Tuple[Dict[str, Any], str]:
    compact = {
        'coarse_challenges': _as_list(_as_dict(challenge_stage).get('coarse_challenges')),
        'taxonomy': _taxonomy_compact_for_reasoning(),
    }
    prompt = PL_HYPOTHESIS_REASONING_PROMPT_V10 + "\n\nINPUT_JSON=\n" + json.dumps(compact, ensure_ascii=False, indent=2)
    messages = [
        {'role': 'system', 'content': 'Output one strict JSON object only.'},
        {'role': 'user', 'content': [{'text': prompt}]},
    ]
    try:
        raw = call_qwen_mm(messages, temperature=0.05, top_p=0.90, max_tokens=1800)
        obj, _err, dbg = parse_json_lenient(raw, stage_name=f'PL_HYPOTHESIS_trial{trial_idx}')
        if obj is None:
            obj = {'pl_hypotheses': []}
            dbg['fallback_used'] = False
        return normalize_pl_hypotheses(obj, challenge_stage, w1_norm, raw, dbg), raw
    except Exception as e:
        raw = ''
        dbg = {
            'stage': f'PL_HYPOTHESIS_trial{trial_idx}',
            'failure_type': 'api_call_failed',
            'api_error': repr(e),
            'fallback_used': False,
            'api_failure': True,
        }
        # v12: In STRICT_PAPER_MODE, return empty list without heuristic fallback
        if STRICT_PAPER_MODE:
            obj = {'pl_hypotheses': []}
            return normalize_pl_hypotheses(obj, challenge_stage, w1_norm, raw, dbg), raw
        else:
            # Non-strict mode: could use heuristic fallback (not implemented in v12)
            obj = {'pl_hypotheses': []}
            return normalize_pl_hypotheses(obj, challenge_stage, w1_norm, raw, dbg), raw


def build_pl_hypothesis_consensus(trials: List[Dict[str, Any]], challenge_consensus: Dict[str, Any], w1_norm: Dict[str, Any]) -> Dict[str, Any]:
    grouped: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {k: [] for k in PL_DEFS}
    raw_pair_best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for tr in trials:
        trial_id = int(_as_dict(tr).get('trial_id', 0))
        for item in _as_list(_as_dict(tr.get('pl_hypothesis_stage')).get('pl_hypotheses')):
            d = _as_dict(item)
            pl_key = _clean_text(d.get('pl_key'))
            if pl_key not in grouped:
                continue
            grouped[pl_key].append((trial_id, d))
            for rel in _as_list(d.get('challenge_to_pl_contributions')):
                rd = _as_dict(rel)
                cid = _clean_text(rd.get('challenge_id'))
                if not cid:
                    continue
                pair_key = (pl_key, cid)
                prev = raw_pair_best.get(pair_key)
                if prev is None or float(rd.get('challenge_to_pl_contribution', 0.0)) > float(prev.get('challenge_to_pl_contribution', 0.0)):
                    raw_pair_best[pair_key] = rd

    raw_meta_by_pl: Dict[str, Dict[str, Any]] = {}
    for pl_key, items in grouped.items():
        if not items:
            continue
        trials_present = sorted({tid for tid, _ in items})
        raw_meta_by_pl[pl_key] = {
            'num_trials_present': len(trials_present),
            'presence_ratio': round(len(trials_present) / max(1, NUM_TRIALS), 4),
            'raw_support_score': round(
                sum(float(_as_dict(d).get('pl_support_score', 0.0)) for _, d in items) / max(1, len(items)),
                4,
            ),
            'proposal_notes': max((_clean_text(_as_dict(d).get('proposal_notes')) for _, d in items), key=len, default='')[:180],
        }

    challenge_lookup = _as_dict(challenge_consensus.get('challenge_by_id'))
    oqs = build_operational_question_stack(w1_norm, challenge_consensus)
    pl_to_bundle_ids: Dict[str, List[str]] = {}
    primary_question_distribution: Dict[str, int] = {}
    secondary_question_total = 0
    secondary_pl_total = 0
    dropped_secondary_pl_count = 0
    rejected_prior_mechanism_count = 0
    viable_trigger_challenge_ids: List[str] = []
    core_trigger_challenge_ids: List[str] = []

    for bundle in _as_list(oqs.get('oqs_bundles')):
        bd = _as_dict(bundle)
        primary_question = _clean_text(bd.get('primary_operational_question'))
        secondary_questions = [_clean_text(q) for q in _as_list(bd.get('secondary_operational_questions')) if _clean_text(q)]
        question_backed_candidates: Dict[str, str] = {}
        primary_pl = _primary_pl_for_operational_question(
            primary_question,
            _clean_text(bd.get('focal_entity_class')),
            _clean_text(bd.get('driving_relevance_hint')),
            _clean_text(bd.get('locality')),
        )
        if primary_pl:
            question_backed_candidates[primary_pl] = primary_question
        for question in secondary_questions:
            pl_key = _primary_pl_for_operational_question(
                question,
                _clean_text(bd.get('focal_entity_class')),
                _clean_text(bd.get('driving_relevance_hint')),
                _clean_text(bd.get('locality')),
            )
            if pl_key and pl_key not in question_backed_candidates:
                question_backed_candidates[pl_key] = question
        generated_only_candidates = [
            pl_key for pl_key, _role in CHALLENGE_TYPE_TO_PL.get(_clean_text(bd.get('challenge_type')), [])
            if pl_key and pl_key not in question_backed_candidates
        ]

        bd['primary_pl'] = ''
        bd['secondary_pls'] = []
        bd['semantic_pl_fit_score'] = 0.0
        bd['pl_priority_rationale'] = ''
        bd['dropped_pl_candidates'] = []
        bd['drop_reasons'] = {}
        bd['pl_candidates'] = []
        if primary_question:
            primary_question_distribution[primary_question] = primary_question_distribution.get(primary_question, 0) + 1

        if _clean_text(bd.get('driving_relevance_hint')) != 'context_only':
            viable_trigger_challenge_ids.append(_clean_text(bd.get('source_challenge_id')))
        if _clean_text(bd.get('driving_relevance_hint')) == 'context_only':
            bd['dropped_pl_candidates'] = list(question_backed_candidates.keys()) + generated_only_candidates
            bd['drop_reasons'] = {
                pl_key: 'context_only bundle cannot create a core PL path.'
                for pl_key in bd['dropped_pl_candidates']
            }
            continue

        for pl_key in generated_only_candidates:
            bd['dropped_pl_candidates'].append(pl_key)
            bd['drop_reasons'][pl_key] = 'candidate generated by static mapping but not supported by any retained operational question.'

        independent_support = _bundle_independent_support(bd)
        weak_far_field_bundle = _is_weak_far_field_bundle(bd)
        primary_fit_score = 0.0
        for pl_key, supporting_question in question_backed_candidates.items():
            question_independent_support = _question_has_independent_bundle_support(
                bd,
                supporting_question or primary_question,
            )
            entity_match = _pl_entity_match_score(pl_key, _clean_text(bd.get('focal_entity_class')))
            locality_match = _pl_locality_match_score(pl_key, _clean_text(bd.get('locality')))
            question_match = 1.0 if supporting_question == primary_question else (0.80 if supporting_question in secondary_questions else 0.45)
            supported_mechanisms, rejected_prior_mechanisms, mechanism_rationale = _select_supported_mechanisms_for_pl(
                pl_key, _as_list(bd.get('mechanism_whitelist'))
            )
            fit_score = _clip01(
                float(bd.get('question_confidence', 0.0)) *
                (0.40 + 0.25 * entity_match + 0.20 * locality_match + 0.10 * question_match + 0.05 * (1.0 if independent_support else 0.0))
            )
            if not supported_mechanisms:
                fit_score *= 0.35
            role = 'primary_candidate' if supporting_question == primary_question and pl_key == primary_pl else 'secondary_candidate'
            criteria_count = sum([
                entity_match >= 0.8,
                locality_match >= 0.75,
                bool(independent_support),
                bool(supporting_question in secondary_questions and supporting_question != primary_question),
            ])
            drop_reasons: List[str] = []
            if pl_key == 'PL_object_existence_or_identity_limitation' and _clean_text(bd.get('focal_entity_class')) in (
                'traffic_control',
                'cone_barrier_workzone',
                'context_display_or_background',
            ):
                drop_reasons.append('broad_object_pl_not_semantically_minimal')
            if not supported_mechanisms:
                drop_reasons.append('no_w1_mechanism_whitelist_support')
            if role == 'primary_candidate' and _clean_text(bd.get('driving_relevance_hint')) != 'critical' and not question_independent_support:
                drop_reasons.append('primary_question_not_independently_supported')
            if role == 'secondary_candidate' and supporting_question not in secondary_questions:
                drop_reasons.append('secondary_pl_missing_distinct_operational_question_support')
            if role == 'secondary_candidate' and not question_independent_support:
                drop_reasons.append('secondary_pl_missing_independent_question_support')
            if role == 'secondary_candidate' and criteria_count < 2:
                drop_reasons.append('secondary_pl_not_semantically_earned')
            if weak_far_field_bundle and pl_key in (
                'PL_drivable_area_boundary_limitation',
                'PL_free_space_occupancy_limitation',
                'PL_object_existence_or_identity_limitation',
            ):
                drop_reasons.append('weak_far_field_candidate_not_driving_minimal')
            if pl_key == 'PL_lane_topology_inference_limitation' and _clean_text(bd.get('locality')) == 'far_ahead' and not _bundle_has_structural_topology_support(bd):
                drop_reasons.append('far_field_topology_without_structural_support')
            if role == 'primary_candidate' and fit_score < 0.32:
                drop_reasons.append('primary_pl_fit_below_minimum')
            if role == 'secondary_candidate' and fit_score < 0.35:
                drop_reasons.append('secondary_pl_fit_below_minimum')
            candidate_rec = {
                'pl_key': pl_key,
                'candidate_role': role,
                'operational_question': supporting_question or primary_question,
                'semantic_pl_fit_score': round(fit_score, 4),
                'supported_mechanisms': supported_mechanisms,
                'rejected_prior_mechanisms': rejected_prior_mechanisms,
                'mechanism_selection_rationale': mechanism_rationale,
                'focal_entity_match': round(entity_match, 4),
                'locality_match': round(locality_match, 4),
                'independent_evidence_support': bool(independent_support),
                'question_independent_support': bool(question_independent_support),
                'distinct_operational_question_support': bool(supporting_question in secondary_questions and supporting_question != primary_question),
            }
            rejected_prior_mechanism_count += len(rejected_prior_mechanisms)
            if drop_reasons:
                bd['dropped_pl_candidates'].append(pl_key)
                bd['drop_reasons'][pl_key] = '; '.join(drop_reasons)[:220]
                candidate_rec['dropped'] = True
                candidate_rec['drop_reason'] = bd['drop_reasons'][pl_key]
                continue
            bd['pl_candidates'].append(candidate_rec)
            if role == 'primary_candidate' and not _clean_text(bd.get('primary_pl')):
                bd['primary_pl'] = pl_key
                bd['semantic_pl_fit_score'] = round(fit_score, 4)
                primary_fit_score = fit_score
                core_trigger_challenge_ids.append(_clean_text(bd.get('source_challenge_id')))
            elif pl_key not in _as_list(bd.get('secondary_pls')) and len(_as_list(bd.get('secondary_pls'))) < 2:
                bd['secondary_pls'].append(pl_key)
            pl_to_bundle_ids.setdefault(pl_key, []).append(_clean_text(bd.get('bundle_id')))
        secondary_question_total += len(secondary_questions)
        secondary_pl_total += len(_as_list(bd.get('secondary_pls')))
        dropped_secondary_pl_count += max(0, len(_as_list(bd.get('dropped_pl_candidates'))) - (1 if _clean_text(bd.get('primary_pl')) else 0))
        bd['pl_priority_rationale'] = (
            f"primary question={primary_question}; primary_pl={_clean_text(bd.get('primary_pl')) or 'none'}; "
            f"secondary_pls={_as_list(bd.get('secondary_pls'))}; fit={primary_fit_score:.2f}"
        )[:220]

    oqs['pl_to_bundle_ids'] = {k: _dedup_preserve(v, max_n=12) for k, v in pl_to_bundle_ids.items()}
    oqs['summary'] = {
        'bundle_count': len(_as_list(oqs.get('oqs_bundles'))),
        'num_driving_relevant_bundles': sum(1 for bundle in _as_list(oqs.get('oqs_bundles')) if _clean_text(_as_dict(bundle).get('driving_relevance_hint')) != 'context_only'),
        'num_context_only_bundles': sum(1 for bundle in _as_list(oqs.get('oqs_bundles')) if _clean_text(_as_dict(bundle).get('driving_relevance_hint')) == 'context_only'),
        'num_viable_primary_pl_bundles': sum(1 for bundle in _as_list(oqs.get('oqs_bundles')) if _clean_text(_as_dict(bundle).get('primary_pl'))),
        'primary_question_distribution': primary_question_distribution,
        'secondary_question_survival_rate': round(secondary_pl_total / max(1, secondary_question_total), 4),
        'dropped_secondary_pl_count': dropped_secondary_pl_count,
        'mechanism_whitelist_size_mean': round(_safe_mean([
            float(len(_as_list(_as_dict(bundle).get('mechanism_whitelist'))))
            for bundle in _as_list(oqs.get('oqs_bundles'))
        ]), 4),
        'rejected_prior_mechanism_count': rejected_prior_mechanism_count,
        'viable_trigger_challenge_ids': _dedup_preserve([cid for cid in viable_trigger_challenge_ids if cid], max_n=24),
        'core_trigger_challenge_ids': _dedup_preserve([cid for cid in core_trigger_challenge_ids if cid], max_n=24),
    }

    aggregated_by_pl: Dict[str, Dict[str, Any]] = {}
    for bundle in _as_list(oqs.get('oqs_bundles')):
        bd = _as_dict(bundle)
        challenge_id = _clean_text(bd.get('source_challenge_id'))
        challenge_obj = _as_dict(challenge_lookup.get(challenge_id))
        if not challenge_id or not challenge_obj:
            continue
        bundle_weight = _bundle_driving_weight(_clean_text(bd.get('driving_relevance_hint')), _clean_text(bd.get('locality')))
        for candidate in _as_list(bd.get('pl_candidates')):
            cd = _as_dict(candidate)
            pl_key = _clean_text(cd.get('pl_key'))
            if pl_key not in PL_DEFS:
                continue
            role = _clean_text(cd.get('candidate_role')) or 'secondary_candidate'
            baseline_rel = _as_dict(raw_pair_best.get((pl_key, challenge_id)))
            if not baseline_rel:
                baseline_rel = compute_challenge_to_pl_contribution(challenge_obj, pl_key, role)
            adjusted_contribution = round(
                float(_as_dict(baseline_rel).get('challenge_to_pl_contribution', 0.0)) *
                float(cd.get('semantic_pl_fit_score', 0.0)) *
                bundle_weight,
                4,
            )
            if adjusted_contribution <= 0.0:
                continue
            rec = aggregated_by_pl.setdefault(pl_key, {
                'pl_key': pl_key,
                'supported_by_challenges': [],
                'challenge_to_pl_contributions': [],
                '_fit_scores': [],
                '_questions': [],
                '_bundle_ids': [],
                '_evidence_refs': [],
                '_focal_regions': [],
                '_localities': [],
                '_driving_relevances': [],
                '_supported_mechanisms': [],
                '_rejected_prior_mechanisms': [],
                '_notes': [],
                '_question_confidences': [],
            })
            rec['supported_by_challenges'] = _dedup_preserve(rec['supported_by_challenges'] + [challenge_id], max_n=12)
            relation = {
                'challenge_id': challenge_id,
                'proposal_role': role,
                'proposal_role_weight': round(_proposal_role_weight(role), 4),
                'taxonomy_fit_score': round(float(_as_dict(baseline_rel).get('taxonomy_fit_score', _taxonomy_fit_for_challenge_pl(_clean_text(challenge_obj.get('challenge_type')), pl_key))), 4),
                'evidence_alignment_score': round(float(cd.get('semantic_pl_fit_score', 0.0)), 4),
                'challenge_priority_score': round(float(challenge_obj.get('challenge_priority_score', 0.0)), 4),
                'challenge_to_pl_contribution': adjusted_contribution,
                'oqs_bundle_id': _clean_text(bd.get('bundle_id')),
                'operational_question': _clean_text(cd.get('operational_question')),
                'bundle_driving_relevance': _clean_text(bd.get('driving_relevance_hint')),
                'bundle_locality': _clean_text(bd.get('locality')),
            }
            rec['challenge_to_pl_contributions'].append(relation)
            rec['_fit_scores'].append(float(cd.get('semantic_pl_fit_score', 0.0)))
            rec['_questions'].append(_clean_text(cd.get('operational_question')))
            rec['_bundle_ids'].append(_clean_text(bd.get('bundle_id')))
            rec['_evidence_refs'].extend(_as_list(bd.get('evidence_refs')))
            rec['_focal_regions'].extend(_as_list(bd.get('focal_regions')))
            rec['_localities'].append(_clean_text(bd.get('locality')))
            rec['_driving_relevances'].append(_clean_text(bd.get('driving_relevance_hint')))
            rec['_supported_mechanisms'].extend(_as_list(cd.get('supported_mechanisms')))
            rec['_rejected_prior_mechanisms'].extend(_as_list(cd.get('rejected_prior_mechanisms')))
            rec['_notes'].append(_clean_text(bd.get('pl_priority_rationale')))
            rec['_question_confidences'].append(float(bd.get('question_confidence', 0.0)))

    full_list: List[Dict[str, Any]] = []
    by_pl: Dict[str, Dict[str, Any]] = {}
    for pl_key, rec in aggregated_by_pl.items():
        meta = _as_dict(raw_meta_by_pl.get(pl_key))
        contrib_map: Dict[str, Dict[str, Any]] = {}
        for rel in _as_list(rec.get('challenge_to_pl_contributions')):
            rd = _as_dict(rel)
            cid = _clean_text(rd.get('challenge_id'))
            if not cid:
                continue
            prev = contrib_map.get(cid)
            if prev is None or float(rd.get('challenge_to_pl_contribution', 0.0)) > float(prev.get('challenge_to_pl_contribution', 0.0)):
                contrib_map[cid] = rd
        contributions = list(contrib_map.values())
        support_score = round(min(1.0, sum(float(_as_dict(x).get('challenge_to_pl_contribution', 0.0)) for x in contributions)), 4)
        challenge_ids = _dedup_preserve(rec.get('supported_by_challenges'), max_n=12)
        challenge_presence = _safe_mean([
            float(_as_dict(challenge_lookup.get(cid)).get('challenge_presence_ratio', 0.0))
            for cid in challenge_ids
            if _as_dict(challenge_lookup.get(cid))
        ])
        presence_ratio = round(max(float(meta.get('presence_ratio', 0.0)), challenge_presence), 4)
        num_trials_present = int(meta.get('num_trials_present', max(1, round(presence_ratio * NUM_TRIALS))))
        question_sequence = _dedup_preserve([q for q in rec.get('_questions', []) if q], max_n=3)
        item = {
            'pl_key': pl_key,
            'supported_by_challenges': challenge_ids,
            'challenge_to_pl_contributions': contributions,
            'pl_support_score': support_score,
            'raw_pl_support_score': round(float(meta.get('raw_support_score', 0.0)), 4),
            'num_trials_present': num_trials_present,
            'presence_ratio': presence_ratio,
            'dominant_supporting_challenges': sorted(challenge_ids)[:4],
            'proposal_notes': _clean_text(meta.get('proposal_notes'))[:180] or _clean_text(max(rec.get('_notes', ['']), key=len, default=''))[:180],
            'primary_operational_question': question_sequence[0] if question_sequence else '',
            'secondary_operational_questions': question_sequence[1:3],
            'question_confidence': round(max(rec.get('_question_confidences') or [0.0]), 4),
            'semantic_pl_fit_score': round(_safe_mean([float(x) for x in rec.get('_fit_scores', [])]), 4),
            'pl_priority_rationale': _clean_text(max(rec.get('_notes', ['']), key=len, default=''))[:220],
            'supported_mechanisms': _dedup_preserve(rec.get('_supported_mechanisms', []), max_n=2),
            'rejected_prior_mechanisms': _dedup_preserve(rec.get('_rejected_prior_mechanisms', []), max_n=4),
            'mechanism_selection_rationale': f"bundle-grounded whitelist selected for {pl_key}"[:220],
            'oqs_bundle_ids': _dedup_preserve(rec.get('_bundle_ids', []), max_n=8),
            'evidence_refs_seed': _dedup_preserve(rec.get('_evidence_refs', []), max_n=12),
            'focal_regions_seed': _dedup_preserve(rec.get('_focal_regions', []), max_n=4),
            'locality': max(rec.get('_localities', ['']), key=lambda loc: (rec.get('_localities', []).count(loc), -_oqs_locality_sort_key(loc)[0])) if rec.get('_localities') else '',
            'driving_relevance': sorted(rec.get('_driving_relevances', ['supportive']), key=lambda x: {'critical': 0, 'supportive': 1, 'context_only': 2}.get(x, 9))[0],
            'preferred_scope_seed': _bundle_primary_scope(_as_dict(oqs.get('bundle_by_id', {})).get(_dedup_preserve(rec.get('_bundle_ids', []), max_n=1)[0], {}), pl_key) if _dedup_preserve(rec.get('_bundle_ids', []), max_n=1) else '',
            'preferred_immediacy_seed': _bundle_immediacy_from_locality(max(rec.get('_localities', ['']), key=lambda loc: (rec.get('_localities', []).count(loc), -_oqs_locality_sort_key(loc)[0])) if rec.get('_localities') else ''),
        }
        full_list.append(item)
        by_pl[pl_key] = item

    full_list.sort(key=lambda x: (-float(x.get('pl_support_score', 0.0)), -float(x.get('presence_ratio', 0.0)), x.get('pl_key', '')))
    for idx, item in enumerate(full_list, start=1):
        item['pl_priority_rank'] = idx
    core_list = [
        x for x in full_list
        if float(x.get('presence_ratio', 0.0)) >= TEACHER_CORE_PHRASE_FLOOR
        and float(x.get('pl_support_score', 0.0)) >= 0.45
        and float(x.get('semantic_pl_fit_score', 0.0)) >= 0.50
    ]
    return {
        'pl_hypotheses_full': full_list,
        'pl_hypotheses_core': core_list,
        'pl_hypothesis_by_pl': by_pl,
        'operational_question_stack': {
            'bundles': _as_list(oqs.get('oqs_bundles')),
            'summary': _as_dict(oqs.get('summary')),
            'pl_to_bundle_ids': _as_dict(oqs.get('pl_to_bundle_ids')),
        },
    }


def _default_export_immediacy(priors: Dict[str, Any], scope: str) -> str:
    """
    v12: Return 'unspecified' to force W1 to provide complete information.
    Verifier will reject candidates with incomplete fields.
    """
    return 'unspecified'



def _infer_export_mechanisms_for_pl(
    pl_key: str,
    supporting_challenges: List[Dict[str, Any]],
    refs: List[str],
    catalog: Dict[str, Any],
    oqs_mechanism_whitelist: Optional[List[str]] = None,
) -> List[str]:
    whitelist = [_clean_text(x) for x in _as_list(oqs_mechanism_whitelist) if _clean_text(x)]
    if not whitelist:
        return []
    supported, _rejected, _rationale = _select_supported_mechanisms_for_pl(pl_key, whitelist)
    return _dedup_preserve([m for m in supported if m in MECHANISM_TAGS], max_n=2)


def derive_minimum_export_attempt(pl_hypothesis: Dict[str, Any], supporting_challenges: List[Dict[str, Any]], w1_norm: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    v11: Strict Paper Mode涓嬶紝濡傛灉evidence涓嶈冻锛岃繑鍥濶one鎴栨爣璁颁负闇€瑕佷汉宸ュ鏍?
    Dev Recovery Mode涓嬩繚鐣欏師鏈夊己琛ラ€昏緫
    """
    catalog = _as_dict(w1_norm.get('canonical_evidence_catalog'))
    pl_key = _clean_text(pl_hypothesis.get('pl_key'))
    priors = _as_dict(PL_SLOT_PRIORS.get(pl_key))
    allowed = _as_dict(PL_TARGET_TO_ALLOWED.get(pl_key))
    refs = _dedup_preserve(
        _as_list(pl_hypothesis.get('evidence_refs_seed')) or
        [r for ch in supporting_challenges for r in _as_list(_as_dict(ch).get('evidence_refs'))],
        max_n=16,
    )
    refs = [r for r in refs if _is_canonical_ref(r)]
    if not refs:
        return {
            'pl_key': pl_key,
            'export_target': None,
            'export_scope': None,
            'export_immediacy': None,
            'export_mechanisms': [],
            'supporting_scopes': [],
            'evidence_refs': [],
            'rejected_prior_mechanisms': _dedup_preserve(_as_list(pl_hypothesis.get('rejected_prior_mechanisms')), max_n=4),
            'mechanism_selection_rationale': _clean_text(pl_hypothesis.get('mechanism_selection_rationale'))[:220],
            'strict_mode_flag': 'insufficient_evidence',
            'needs_human_anchor': True,
            'grounding_quality': 'failed',
        }
    if refs:
        export_target = _clean_text(
            (_as_list(priors.get('primary_target_tags')) or
             _as_list(allowed.get('target_tags')) or
             TARGET_TAGS)[0]
        ) or None
        export_scope = _clean_text(pl_hypothesis.get('preferred_scope_seed'))
        if export_scope not in SCOPE_TAGS:
            export_scope = _choose_scope_from_refs_and_priors(refs, priors, catalog)
        export_scope = export_scope if export_scope in SCOPE_TAGS else None
        export_immediacy = _clean_text(pl_hypothesis.get('preferred_immediacy_seed'))
        if export_immediacy not in IMMEDIACY_BANDS and export_scope:
            export_immediacy = _default_export_immediacy(priors, export_scope)
        export_immediacy = export_immediacy if export_immediacy in IMMEDIACY_BANDS else None
        export_mechanisms = _dedup_preserve(
            [m for m in _as_list(pl_hypothesis.get('supported_mechanisms')) if m in MECHANISM_TAGS],
            max_n=2,
        )
        result = {
            'pl_key': pl_key,
            'export_target': export_target,
            'export_scope': export_scope,
            'export_immediacy': export_immediacy,
            'export_mechanisms': export_mechanisms,
            'supporting_scopes': _derive_supporting_scopes(refs, catalog, export_scope) if export_scope else [],
            'evidence_refs': refs,
            'rejected_prior_mechanisms': _dedup_preserve(_as_list(pl_hypothesis.get('rejected_prior_mechanisms')), max_n=4),
            'mechanism_selection_rationale': _clean_text(pl_hypothesis.get('mechanism_selection_rationale'))[:220],
        }
        if STRICT_PAPER_MODE and (not export_target or not export_scope or not export_immediacy or not export_mechanisms):
            result['strict_mode_flag'] = 'incomplete_quartet'
            result['needs_human_anchor'] = True
            result['grounding_quality'] = 'partial'
        return result
    if False:

    # v11: 妫€鏌vidence鍏呭垎鎬?
        if False:
            # Strict妯″紡锛氫笉寮鸿ˉ锛岃繑鍥炴爣璁?
            return {
                'pl_key': pl_key,
                'export_target': None,
                'export_scope': None,
                'export_immediacy': None,
                'export_mechanisms': [],
                'evidence_refs': [],
                'strict_mode_flag': 'insufficient_evidence',
                'needs_human_anchor': True,
                'grounding_quality': 'failed',
            }
        elif False:
            # Dev妯″紡锛氬皾璇曚粠鍏朵粬鏉ユ簮鑾峰彇refs
            refs = _dedup_preserve(_as_list(pl_hypothesis.get('evidence_refs_seed')), max_n=16)
            if not refs:
                for bucket in ('regions', 'objects', 'notes'):
                    for rec in _as_list(catalog.get(bucket)):
                        cr = _clean_text(_as_dict(rec).get('canonical_ref'))
                        if cr:
                            refs.append(cr)
                    if refs:
                        break
        else:
            # 榛樿琛屼负锛氬皾璇昮allback
            refs = _dedup_preserve(_as_list(pl_hypothesis.get('evidence_refs_seed')), max_n=16)
            if not refs:
                for bucket in ('regions', 'objects', 'notes'):
                    for rec in _as_list(catalog.get(bucket)):
                        cr = _clean_text(_as_dict(rec).get('canonical_ref'))
                        if cr:
                            refs.append(cr)
                    if refs:
                        break

    # v11: target鎺ㄥ - Strict妯″紡涓嬮渶瑕乪vidence鏀寔
    if refs:
        export_target = _clean_text(
            (_as_list(priors.get('primary_target_tags')) or
             _as_list(allowed.get('target_tags')) or
             TARGET_TAGS)[0]
        )
    else:
        export_target = None

    # v11: scope鎺ㄥ - 浼樺厛浠巈vidence鎺ㄥ
    export_scope = _choose_scope_from_refs_and_priors(refs, priors, catalog) if refs else None
    if False and not export_scope:
        export_scope = _clean_text(
            (_as_list(priors.get('preferred_scope_tags')) or ['front_center'])[0]
        )
        if False:
            pass
            pass
            pass

    # v11: immediacy鎺ㄥ
    if export_scope:
        export_immediacy = _default_export_immediacy(priors, export_scope)
        if not export_immediacy or export_immediacy not in IMMEDIACY_BANDS:
            if False:
                export_immediacy = _clean_text(
                    (_as_list(priors.get('preferred_immediacy_bands')) or ['near_forward'])[0]
                )
                if False:
                    pass
            else:
                export_immediacy = None
    else:
        export_immediacy = None

    # v11: mechanisms鎺ㄥ - 浼樺厛浠巈vidence鎺ㄥ
    if refs:
        export_mechanisms = _infer_export_mechanisms_for_pl(pl_key, supporting_challenges, refs, catalog)
        export_mechanisms = _dedup_preserve([m for m in export_mechanisms if m in MECHANISM_TAGS], max_n=2)
    else:
        export_mechanisms = []

    if False and not export_mechanisms:
        export_mechanisms = (
            _as_list(priors.get('primary_mechanism_tags'))[:1] or
            _as_list(allowed.get('mechanism_tags'))[:1] or
            [MECHANISM_TAGS[0]]
        )
        if False:
            pass
    result = {
        'pl_key': pl_key,
        'export_target': export_target,
        'export_scope': export_scope,
        'export_immediacy': export_immediacy,
        'export_mechanisms': export_mechanisms,
        'supporting_scopes': _derive_supporting_scopes(refs, catalog, export_scope) if export_scope else [],
        'evidence_refs': refs,
    }

    # v11: 娣诲姞璐ㄩ噺鏍囪
    if STRICT_PAPER_MODE and (not export_target or not export_scope or not export_immediacy or not export_mechanisms):
        result['strict_mode_flag'] = 'incomplete_quartet'
        result['needs_human_anchor'] = True
        result['grounding_quality'] = 'partial'

    return result


def score_package_exportability(package: Dict[str, Any], pl_hypothesis: Dict[str, Any]) -> float:
    """Score how exportable a PL package is, grounded in the taxonomy and evidence.

    Design principle (paper narrative):
    - quartet_complete is necessary but not sufficient; a complete but evidence-weak package
      should not outrank a well-supported one.
    - pl_support_score reflects how strongly the visible scene challenges support this PL;
      it is the primary evidence-grounding signal and deserves the highest weight.
    - taxonomy_target_fit rewards packages whose export_target matches the PL's primary
      semantic intent (from PL_SLOT_PRIORS), distinguishing correct attribution from drift.
    - evidence_concentration rewards packages with a focused, non-trivial evidence base.
    - ref_integrity penalises non-canonical refs that would fail downstream validation.
    """
    export_attempt = _as_dict(package.get('minimum_export_attempt'))
    pl_key = _clean_text(pl_hypothesis.get('pl_key') if isinstance(pl_hypothesis, dict) else package.get('pl_key'))
    quartet_complete = 1.0 if (
        _clean_text(export_attempt.get('export_target')) and
        _clean_text(export_attempt.get('export_scope')) and
        _clean_text(export_attempt.get('export_immediacy')) and
        _as_list(export_attempt.get('export_mechanisms'))
    ) else 0.0
    support = float(_as_dict(pl_hypothesis).get('pl_support_score', 0.0))
    refs_core = _as_list(package.get('evidence_refs_core'))
    evidence_concentration = 1.0 if 2 <= len(refs_core) <= 6 else (0.82 if refs_core else 0.0)
    # taxonomy_target_fit: does the export_target match this PL's primary semantic intent?
    priors = _as_dict(PL_SLOT_PRIORS.get(pl_key))
    primary_targets = [_clean_text(t) for t in _as_list(priors.get('primary_target_tags'))]
    secondary_targets = [_clean_text(t) for t in _as_list(priors.get('secondary_target_tags'))]
    export_target = _clean_text(export_attempt.get('export_target'))
    if export_target and export_target in primary_targets:
        taxonomy_target_fit = 1.0
    elif export_target and export_target in secondary_targets:
        taxonomy_target_fit = 0.70
    elif export_target and quartet_complete:
        taxonomy_target_fit = 0.40  # has a target but it's off-taxonomy for this PL
    else:
        taxonomy_target_fit = 0.0
    ref_integrity = 1.0 if not _as_list(package.get('noncanonical_refs_found')) else 0.0
    score = max(0.0, min(1.0,
        0.20 * quartet_complete +
        0.30 * min(1.0, support) +
        0.20 * evidence_concentration +
        0.20 * taxonomy_target_fit +
        0.10 * ref_integrity
    ))
    return round(score, 4)


def _retention_band_from_score(score: float, support_score: float = -1.0) -> str:
    """Determine retention band from evidence-grounded scores.

    Paper narrative: retention_band reflects how strongly the visible scene
    evidence supports this PL as a *dominant* limitation (primary), a
    *contributing* limitation (secondary), or a *speculative* one (background).

    pl_support_score is the primary discriminator because it directly encodes
    how much the observed scene challenges contribute to this PL.
    package_exportability_score (passed as `score`) is used as a secondary
    gate: even a well-supported PL must produce a viable export quartet.

    Thresholds (derived from taxonomy priors and cross-trial calibration):
      primary:    support >= 0.70 AND exportability >= 0.75
      secondary:  support >= 0.45 AND exportability >= 0.52
      background: otherwise
    """
    if support_score < 0.0:
        # Legacy call-site without support_score: fall back to exportability-only threshold
        if score >= 0.75:
            return 'primary'
        if score >= 0.52:
            return 'secondary'
        return 'background'
    # Dual-gate: both support and exportability must clear their thresholds
    if support_score >= 0.70 and score >= 0.75:
        return 'primary'
    if support_score >= 0.45 and score >= 0.52:
        return 'secondary'
    return 'background'


def _default_package_from_hypothesis(pl_hypothesis: Dict[str, Any], supporting_challenges: List[Dict[str, Any]], w1_norm: Dict[str, Any]) -> Dict[str, Any]:
    pl_key = _clean_text(pl_hypothesis.get('pl_key'))
    refs = _dedup_preserve([r for ch in supporting_challenges for r in _as_list(_as_dict(ch).get('evidence_refs'))], max_n=16)
    # In strict paper mode, package candidates must stay evidence-derived.
    # Dev/compatibility modes may still backfill references for debugging.
    if False and not refs:
        refs = _dedup_preserve(_as_list(pl_hypothesis.get('evidence_refs_seed')), max_n=16)
    if False and not refs:
        catalog = _as_dict(w1_norm.get('canonical_evidence_catalog'))
        for bucket in ('regions', 'objects', 'notes'):
            for rec in _as_list(catalog.get(bucket)):
                cr = _clean_text(_as_dict(rec).get('canonical_ref'))
                if cr:
                    refs.append(cr)
            if refs:
                break
    evidence_core = _dedup_preserve(refs[:6], max_n=6)
    evidence_context = _dedup_preserve(refs[:12], max_n=12)
    dominant_refs = [r for r in evidence_core if r.startswith('EO_')][:2] or evidence_core[:1]
    export_attempt = derive_minimum_export_attempt(pl_hypothesis, supporting_challenges, w1_norm)
    pkg = {
        'pl_key': _clean_text(pl_hypothesis.get('pl_key')),
        'supporting_challenges': [_clean_text(_as_dict(ch).get('challenge_id')) for ch in supporting_challenges if _clean_text(_as_dict(ch).get('challenge_id'))],
        'challenge_explanation': ' '.join(_clean_text(_as_dict(ch).get('challenge_text')) for ch in supporting_challenges)[:220],
        'dominant_focal_type': 'object' if dominant_refs and dominant_refs[0].startswith('EO_') else 'region',
        'dominant_focal_refs': dominant_refs,
        'minimum_export_attempt': export_attempt,
        'retention_band_candidate': 'background',
        'evidence_refs_core': evidence_core,
        'evidence_refs_context': evidence_context,
        'package_confidence': round(min(1.0, 0.55 + 0.35 * float(pl_hypothesis.get('pl_support_score', 0.0))), 4),
        'package_source': 'evidence_derived',
        'package_ref_integrity': 1.0,
        'noncanonical_refs_found': [],
    }
    ex = _as_dict(pkg.get('minimum_export_attempt'))
    if False:
        # Final safety only for dev/debug modes: ensure quartet is never empty.
        priors_fb = _as_dict(PL_SLOT_PRIORS.get(pl_key))
        allowed_fb = _as_dict(PL_TARGET_TO_ALLOWED.get(pl_key))
        if not _clean_text(ex.get('export_target')):
            ex['export_target'] = _clean_text((_as_list(priors_fb.get('primary_target_tags')) or _as_list(allowed_fb.get('target_tags')) or TARGET_TAGS)[0])
        if not _clean_text(ex.get('export_scope')) or ex.get('export_scope') not in SCOPE_TAGS:
            ex['export_scope'] = _clean_text((_as_list(priors_fb.get('preferred_scope_tags')) or ['front_center'])[0])
        if not _clean_text(ex.get('export_immediacy')) or ex.get('export_immediacy') not in IMMEDIACY_BANDS:
            ex['export_immediacy'] = _clean_text((_as_list(priors_fb.get('preferred_immediacy_bands')) or ['near_forward'])[0])
        if not _as_list(ex.get('export_mechanisms')):
            ex['export_mechanisms'] = _as_list(priors_fb.get('primary_mechanism_tags'))[:1] or _as_list(allowed_fb.get('mechanism_tags'))[:1] or [MECHANISM_TAGS[0]]
        pkg['minimum_export_attempt'] = ex
    pkg['package_exportability_score'] = score_package_exportability(pkg, pl_hypothesis)
    pkg['retention_band_candidate'] = _retention_band_from_score(pkg['package_exportability_score'], float(pl_hypothesis.get('pl_support_score', 0.0)))
    pkg['exportability_rationale'] = (
        f"evidence-derived proposal; support={float(pl_hypothesis.get('pl_support_score', 0.0)):.2f}; "
        f"package score={pkg['package_exportability_score']:.2f}"
    )
    return pkg


def normalize_pl_structured_package(obj: Optional[Dict[str, Any]], pl_item: Dict[str, Any], w1_norm: Dict[str, Any], raw: str = '', dbg: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    supporting_challenges = [_as_dict(ch) for ch in _as_list(pl_item.get('_supporting_challenges_debug'))]
    base = _default_package_from_hypothesis(pl_item, supporting_challenges, w1_norm)
    if obj is None:
        out = dict(base)
        out['minimum_export_attempt'] = {
            'export_target': '',
            'export_scope': '',
            'export_immediacy': '',
            'export_mechanisms': [],
            'supporting_scopes': [],
        }
        out['package_source'] = 'strict_empty_candidate' if STRICT_PAPER_MODE else 'empty_candidate'
        out['package_confidence'] = 0.0
        out['package_exportability_score'] = 0.0
        out['retention_band_candidate'] = 'background'
        out['exportability_rationale'] = 'structured package stage returned no valid export; no quartet backfill applied.'
        out['strict_mode_flag'] = 'missing_structured_package'
    else:
        d = _as_dict(_as_dict(obj).get('pl_package'))
        catalog = _as_dict(w1_norm.get('canonical_evidence_catalog'))
        export_attempt = _as_dict(d.get('minimum_export_attempt'))
        base_ex = _as_dict(base.get('minimum_export_attempt'))
        # Validate export_target against this PL's allowed targets from PL_SLOT_PRIORS.
        # If LLM outputs a target that belongs to a different PL (e.g. drivable_boundary
        # for PL_free_space_occupancy), correct it to the PL's primary_target_tags[0].
        # This is a taxonomy-grounded correction, not a hardcode patch.
        _pl_key_for_clean = _clean_text(pl_item.get('pl_key'))
        _priors_for_clean = _as_dict(PL_SLOT_PRIORS.get(_pl_key_for_clean))
        _allowed_for_clean = _as_dict(PL_TARGET_TO_ALLOWED.get(_pl_key_for_clean))
        _primary_targets = [_clean_text(t) for t in _as_list(_priors_for_clean.get('primary_target_tags'))]
        _secondary_targets = [_clean_text(t) for t in _as_list(_priors_for_clean.get('secondary_target_tags'))]
        _all_allowed_targets = [_clean_text(t) for t in _as_list(_as_dict(_allowed_for_clean).get('target_tags'))] or _primary_targets + _secondary_targets
        _raw_target = _clean_text(export_attempt.get('export_target'))
        if _raw_target and _raw_target in _all_allowed_targets:
            _resolved_target = _raw_target  # LLM output is taxonomy-compliant
        else:
            _resolved_target = ''
        cleaned = {
            'export_target': _resolved_target,
            'export_scope': _clean_text(export_attempt.get('export_scope')) if _clean_text(export_attempt.get('export_scope')) in SCOPE_TAGS else '',
            'export_immediacy': _clean_text(export_attempt.get('export_immediacy')) if _clean_text(export_attempt.get('export_immediacy')) in IMMEDIACY_BANDS else '',
            'export_mechanisms': _dedup_preserve(
                [_clean_text(m) for m in _as_list(export_attempt.get('export_mechanisms')) if _clean_text(m) in MECHANISM_TAGS],
                max_n=2,
            ),
            'supporting_scopes': _dedup_preserve(
                [_clean_text(s) for s in _as_list(export_attempt.get('supporting_scopes')) if _clean_text(s) in SCOPE_TAGS],
                max_n=3,
            ),
        }
        out = {
            'pl_key': _clean_text(d.get('pl_key')) or _clean_text(pl_item.get('pl_key')),
            'supporting_challenges': [_clean_text(cid) for cid in _as_list(d.get('supporting_challenges')) if _clean_text(cid)] or _as_list(pl_item.get('supported_by_challenges')),
            'challenge_explanation': _clean_text(d.get('challenge_explanation'))[:220] or base['challenge_explanation'],
            'dominant_focal_type': _clean_text(d.get('dominant_focal_type')) or base['dominant_focal_type'],
            'dominant_focal_refs': _project_refs_to_canonical(_as_list(d.get('dominant_focal_refs')), catalog)[:2] or _as_list(base.get('dominant_focal_refs'))[:2],
            'minimum_export_attempt': cleaned,
            'retention_band_candidate': _clean_text(d.get('retention_band_candidate')) or base['retention_band_candidate'],
            'evidence_refs_core': _project_refs_to_canonical(_as_list(d.get('evidence_refs_core')), catalog)[:8] or _as_list(base.get('evidence_refs_core'))[:8],
            'evidence_refs_context': _project_refs_to_canonical(_as_list(d.get('evidence_refs_context')), catalog)[:12] or _as_list(base.get('evidence_refs_context'))[:12],
            'package_confidence': round(max(0.0, min(1.0, float(d.get('package_confidence', base['package_confidence'])))), 4),
            'package_source': 'llm',
            # NOTE: candidate_*/structured_* fields are explicitly excluded here to prevent
            # dual-track field leakage into retained exports (validate_final_export_integrity would reject them)
        }
        noncanonical = [r for r in _as_list(out.get('evidence_refs_core')) + _as_list(out.get('evidence_refs_context')) + _as_list(out.get('dominant_focal_refs')) if r and not re.match(r'^(ER|EO|EN)_[A-Za-z0-9]+$', r)]
        out['noncanonical_refs_found'] = noncanonical[:12]
        out['package_ref_integrity'] = 0.0 if noncanonical else 1.0
        out['package_exportability_score'] = round(max(0.0, min(1.0, float(d.get('package_exportability_score', score_package_exportability(out, pl_item))))), 4)
        out['retention_band_candidate'] = _retention_band_from_score(out['package_exportability_score'], float(pl_item.get('pl_support_score', 0.0))) if _clean_text(out['retention_band_candidate']) not in ('primary', 'secondary', 'background') else out['retention_band_candidate']
        out['exportability_rationale'] = _clean_text(d.get('exportability_rationale'))[:220] or f"package score={out['package_exportability_score']:.2f}; support={float(pl_item.get('pl_support_score', 0.0)):.2f}"
    # Strict paper mode keeps incomplete candidates incomplete; no taxonomy completion.
    ex = _as_dict(out.get('minimum_export_attempt'))
    base_ex = _as_dict(base.get('minimum_export_attempt'))
    if False:
        pl_key_fb = _clean_text(pl_item.get('pl_key'))
        priors_fb = _as_dict(PL_SLOT_PRIORS.get(pl_key_fb))
        allowed_fb = _as_dict(PL_TARGET_TO_ALLOWED.get(pl_key_fb))
        if not _clean_text(ex.get('export_target')):
            ex['export_target'] = _clean_text(base_ex.get('export_target')) or _clean_text((_as_list(priors_fb.get('primary_target_tags')) or _as_list(allowed_fb.get('target_tags')) or TARGET_TAGS)[0])
        if not _clean_text(ex.get('export_scope')) or _clean_text(ex.get('export_scope')) not in SCOPE_TAGS:
            ex['export_scope'] = _clean_text(base_ex.get('export_scope')) or _clean_text((_as_list(priors_fb.get('preferred_scope_tags')) or ['front_center'])[0])
        if not _clean_text(ex.get('export_immediacy')) or _clean_text(ex.get('export_immediacy')) not in IMMEDIACY_BANDS:
            ex['export_immediacy'] = _clean_text(base_ex.get('export_immediacy')) or _clean_text((_as_list(priors_fb.get('preferred_immediacy_bands')) or ['near_forward'])[0])
        if not _as_list(ex.get('export_mechanisms')):
            ex['export_mechanisms'] = _as_list(base_ex.get('export_mechanisms')) or _as_list(priors_fb.get('primary_mechanism_tags'))[:1] or _as_list(allowed_fb.get('mechanism_tags'))[:1] or [MECHANISM_TAGS[0]]
    else:
        if _clean_text(ex.get('export_scope')) not in SCOPE_TAGS:
            ex['export_scope'] = ''
        if _clean_text(ex.get('export_immediacy')) not in IMMEDIACY_BANDS:
            ex['export_immediacy'] = ''
        ex['export_mechanisms'] = _dedup_preserve([_clean_text(m) for m in _as_list(ex.get('export_mechanisms')) if _clean_text(m) in MECHANISM_TAGS], max_n=2)
    out['minimum_export_attempt'] = ex
    if not out.get('package_exportability_score'):
        out['package_exportability_score'] = score_package_exportability(out, pl_item)
    out['retention_band_candidate'] = _retention_band_from_score(float(out.get('package_exportability_score', 0.0)), float(pl_item.get('pl_support_score', 0.0)))
    out['exportability_rationale'] = _clean_text(out.get('exportability_rationale')) or (
        'strict evidence-derived candidate retained without fallback completion'
    )
    if 'package_ref_integrity' not in out:
        out['package_ref_integrity'] = 1.0
        out['noncanonical_refs_found'] = []
    if STRICT_PAPER_MODE and not _export_is_complete({'retained_export': out.get('minimum_export_attempt', {})}):
        out['strict_mode_flag'] = 'incomplete_quartet'
    return {'pl_package': out, 'package_quality_meta': {'parsed_ok': obj is not None, 'package_ref_integrity': out['package_ref_integrity']}, '_debug_json': dbg or {}, '_raw': raw[:4000]}


def run_pl_structured_package_for_pl(w1_norm: Dict[str, Any], pl_item: Dict[str, Any], challenge_lookup: Dict[str, Dict[str, Any]], trial_idx: int = 0) -> Tuple[Dict[str, Any], str]:
    pl_key = _clean_text(pl_item.get('pl_key'))
    linked_challenges = [_as_dict(challenge_lookup.get(cid)) for cid in _as_list(pl_item.get('supported_by_challenges')) if _as_dict(challenge_lookup.get(cid))]
    pl_item_local = dict(pl_item)
    pl_item_local['_supporting_challenges_debug'] = linked_challenges
    compact = {
        'pl_hypothesis': {k: v for k, v in pl_item.items() if not str(k).startswith('_')},
        'linked_challenges': linked_challenges,
        'taxonomy_priors': {
            'pl_slot_priors': _as_dict(PL_SLOT_PRIORS.get(pl_key)),
            'pl_target_to_allowed': _as_dict(PL_TARGET_TO_ALLOWED.get(pl_key)),
        },
        'compact_w1': _compact_w1_for_v8_2(_as_dict(w1_norm.get('scene_understanding')), _as_dict(w1_norm.get('canonical_evidence_catalog'))),
    }
    prompt = PL_STRUCTURED_PACKAGE_PROMPT_V10 + "\n\nPACKAGE_INPUT=\n" + json.dumps(compact, ensure_ascii=False, indent=2)
    messages = [
        {'role': 'system', 'content': 'Output one strict JSON object only.'},
        {'role': 'user', 'content': [_image_content_item(), {'text': prompt}]},
    ]
    try:
        raw = call_qwen_mm(messages, temperature=0.10, top_p=0.90, max_tokens=1800)
        obj, _err, dbg = parse_json_lenient(raw, stage_name=f'PL_PACKAGE_{pl_key}_trial{trial_idx}')
        if obj is None:
            dbg['fallback_used'] = False
            return normalize_pl_structured_package(None, pl_item_local, w1_norm, raw, dbg), raw
        return normalize_pl_structured_package(obj, pl_item_local, w1_norm, raw, dbg), raw
    except Exception as e:
        raw = ''
        dbg = {
            'stage': f'PL_PACKAGE_{pl_key}_trial{trial_idx}',
            'failure_type': 'api_call_failed',
            'api_error': repr(e),
            'fallback_used': False,
        }
        return normalize_pl_structured_package(None, pl_item_local, w1_norm, raw, dbg), raw


def _majority_scalar(items: List[Dict[str, Any]], field: str) -> str:
    counts: Dict[str, Tuple[int, float]] = {}
    for it in items:
        val = _clean_text(it.get(field))
        if not val:
            continue
        cnt, score = counts.get(val, (0, 0.0))
        counts[val] = (cnt + 1, score + float(it.get('package_confidence', 0.0)))
    if not counts:
        return ''
    return sorted(counts.items(), key=lambda kv: (-kv[1][0], -kv[1][1], kv[0]))[0][0]


def _majority_list(items: List[Dict[str, Any]], field: str, max_n: int = 2) -> List[str]:
    counts: Dict[str, int] = {}
    scores: Dict[str, float] = {}
    for it in items:
        for val in _as_list(it.get(field)):
            vv = _clean_text(val)
            if not vv:
                continue
            counts[vv] = counts.get(vv, 0) + 1
            scores[vv] = scores.get(vv, 0.0) + float(it.get('package_confidence', 0.0))
    ranked = sorted(counts.keys(), key=lambda x: (-counts[x], -scores[x], x))
    return ranked[:max_n]


def build_pl_package_consensus(trials: List[Dict[str, Any]], pl_hypothesis_consensus: Dict[str, Any], challenge_consensus: Dict[str, Any], w1_norm: Dict[str, Any]) -> Dict[str, Any]:
    grouped: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {k: [] for k in PL_DEFS}
    total_trial_package_count = 0
    for tr in trials:
        trial_id = int(_as_dict(tr).get('trial_id', 0))
        for pkg in _as_list(tr.get('pl_packages')):
            d = _as_dict(pkg)
            inner = _as_dict(d.get('pl_package') or d)
            pl_key = _clean_text(inner.get('pl_key'))
            if pl_key in grouped:
                grouped[pl_key].append((trial_id, inner))
                total_trial_package_count += 1

    full_packages: List[Dict[str, Any]] = []
    by_pl: Dict[str, Dict[str, Any]] = {}
    hyp_lookup = {
        _clean_text(_as_dict(hyp).get('pl_key')): _as_dict(hyp)
        for hyp in _as_list(pl_hypothesis_consensus.get('pl_hypotheses_full'))
        if _clean_text(_as_dict(hyp).get('pl_key'))
    }
    bundle_by_id = {
        _clean_text(_as_dict(bundle).get('bundle_id')): _as_dict(bundle)
        for bundle in _as_list(_as_dict(pl_hypothesis_consensus.get('operational_question_stack')).get('bundles'))
        if _clean_text(_as_dict(bundle).get('bundle_id'))
    }
    challenge_lookup = _as_dict(challenge_consensus.get('challenge_by_id'))

    for pl_key, hyp in hyp_lookup.items():
        items = grouped.get(pl_key, [])
        trials_present = sorted({tid for tid, _ in items})
        inner_items = [d for _, d in items]
        supporting_challenges = [
            _as_dict(challenge_lookup.get(cid))
            for cid in _as_list(hyp.get('supported_by_challenges'))
            if _as_dict(challenge_lookup.get(cid))
        ]
        export_attempt = derive_minimum_export_attempt(hyp, supporting_challenges, w1_norm)
        if export_attempt is None:
            continue
        bundle_ids = [_clean_text(bid) for bid in _as_list(hyp.get('oqs_bundle_ids')) if _clean_text(bid)]
        bundle_records = [_as_dict(bundle_by_id.get(bid)) for bid in bundle_ids if _as_dict(bundle_by_id.get(bid))]
        evidence_core = _dedup_preserve(
            [r for bundle in bundle_records for r in _as_list(bundle.get('evidence_refs'))] or _as_list(hyp.get('evidence_refs_seed')),
            max_n=8,
        )
        evidence_context = _dedup_preserve(
            evidence_core + [r for bundle in bundle_records for r in _as_list(bundle.get('evidence_refs'))],
            max_n=12,
        )
        dominant_focal_refs = _dedup_preserve(
            [r for bundle in bundle_records for r in _as_list(bundle.get('focal_objects'))] or
            [r for r in evidence_core if _clean_text(r).startswith('EO_')] or
            evidence_core[:1],
            max_n=2,
        )
        package = {
            'pl_key': pl_key,
            'supported_by_challenges': _dedup_preserve(_as_list(hyp.get('supported_by_challenges')), max_n=8),
            'supporting_challenges': _dedup_preserve(_as_list(hyp.get('supported_by_challenges')), max_n=8),
            'challenge_explanation': (
                max((_clean_text(_as_dict(item).get('challenge_explanation')) for item in inner_items), key=len, default='')[:220] or
                ' '.join(_clean_text(_as_dict(ch).get('challenge_text')) for ch in supporting_challenges)[:220] or
                _clean_text(hyp.get('pl_priority_rationale'))[:220]
            ),
            'dominant_focal_type': 'object' if dominant_focal_refs and _clean_text(dominant_focal_refs[0]).startswith('EO_') else 'region',
            'dominant_focal_refs': dominant_focal_refs,
            'minimum_export_attempt': export_attempt,
            'evidence_refs_core': evidence_core,
            'evidence_refs_context': evidence_context,
            'num_trials_present': len(trials_present),
            'presence_ratio': round(float(hyp.get('presence_ratio', len(trials_present) / max(1, NUM_TRIALS))), 4),
            'pl_support_score': round(float(hyp.get('pl_support_score', 0.0)), 4),
            'package_confidence': round(
                _safe_mean([float(_as_dict(item).get('package_confidence', 0.0)) for item in inner_items]) or
                min(1.0, 0.55 + 0.35 * float(hyp.get('pl_support_score', 0.0))),
                4,
            ),
            'package_ref_integrity': 1.0,
            'noncanonical_refs_found': [],
            'package_source': 'oqs_consensus',
            'oqs_bundle_ids': bundle_ids,
            'primary_operational_question': _clean_text(hyp.get('primary_operational_question')),
            'secondary_operational_questions': _as_list(hyp.get('secondary_operational_questions')),
            'semantic_pl_fit_score': round(float(hyp.get('semantic_pl_fit_score', 0.0)), 4),
            'driving_relevance': _clean_text(hyp.get('driving_relevance')),
            'locality': _clean_text(hyp.get('locality')),
            'pl_priority_rank': int(hyp.get('pl_priority_rank', 0) or 0),
            'pl_priority_rationale': _clean_text(hyp.get('pl_priority_rationale'))[:220],
            'supported_mechanisms': _dedup_preserve(_as_list(hyp.get('supported_mechanisms')), max_n=2),
            'rejected_prior_mechanisms': _dedup_preserve(_as_list(hyp.get('rejected_prior_mechanisms')), max_n=4),
            'mechanism_selection_rationale': _clean_text(hyp.get('mechanism_selection_rationale'))[:220],
        }
        package['package_exportability_score'] = score_package_exportability(package, hyp)
        package['retention_priority_score'] = round(max(0.0, min(1.0,
            0.55 * float(package.get('pl_support_score', 0.0)) +
            0.45 * float(package.get('package_exportability_score', 0.0))
        )), 4)
        package['retention_band'] = _retention_band_from_score(
            float(package.get('package_exportability_score', 0.0)),
            float(package.get('pl_support_score', 0.0)),
        )
        if _clean_text(_as_dict(package.get('minimum_export_attempt')).get('strict_mode_flag')):
            package['strict_mode_flag'] = _clean_text(_as_dict(package.get('minimum_export_attempt')).get('strict_mode_flag'))
        full_packages.append(package)
        by_pl[pl_key] = package

    full_packages.sort(key=lambda x: (-float(x.get('retention_priority_score', 0.0)), -float(x.get('pl_support_score', 0.0)), x.get('pl_key', '')))
    for idx, pkg in enumerate(full_packages, start=1):
        pkg['retention_priority_rank'] = idx
    return {
        'retained_packages': full_packages,
        'package_by_pl': by_pl,
        'total_trial_package_count': total_trial_package_count,
    }



def build_trigger_condition_consensus(challenge_consensus: Dict[str, Any], pl_hypothesis_consensus: Dict[str, Any]) -> Dict[str, Any]:
    oqs_summary = _as_dict(_as_dict(pl_hypothesis_consensus.get('operational_question_stack')).get('summary'))
    viable_ids = {
        _clean_text(cid)
        for cid in _as_list(oqs_summary.get('viable_trigger_challenge_ids'))
        if _clean_text(cid)
    }
    core_ids = {
        _clean_text(cid)
        for cid in _as_list(oqs_summary.get('core_trigger_challenge_ids'))
        if _clean_text(cid)
    }
    by_id: Dict[str, Dict[str, Any]] = {}
    full: List[Dict[str, Any]] = []
    for ch in _as_list(challenge_consensus.get('coarse_challenges_full')):
        d = _as_dict(ch)
        ch_id = _clean_text(d.get('challenge_id'))
        if viable_ids and ch_id not in viable_ids:
            continue
        tc = {
            'tc_id': ch_id,
            'trigger_condition_type': _clean_text(d.get('challenge_type')),
            'trigger_condition_text': _clean_text(d.get('challenge_text')),
            'evidence_refs': _as_list(d.get('evidence_refs')),
            'focal_regions': _as_list(d.get('focal_regions')),
            'focal_objects': _as_list(d.get('focal_objects')),
            'trigger_presence_ratio': round(float(d.get('challenge_presence_ratio', 0.0)), 4),
            'trigger_confidence': round(float(d.get('challenge_confidence', 0.0)), 4),
            'trigger_priority_score': round(float(d.get('challenge_priority_score', 0.0)), 4),
        }
        full.append(tc)
        if ch_id:
            by_id[ch_id] = tc
    core = [tc for tc in full if _clean_text(tc.get('tc_id')) in core_ids]
    return {
        'trigger_conditions_full': full,
        'trigger_conditions_core': core,
        'trigger_condition_by_id': by_id,
    }



def _compute_trigger_gate_status(
    trigger_consensus: Dict[str, Any],
    pl_hypothesis_consensus: Dict[str, Any],
    package_consensus: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> Dict[str, Any]:
    scene_understanding = _as_dict(w1_norm.get('scene_understanding'))
    degradation_types = _collect_w1_degradation_types(scene_understanding)
    full_triggers_empty = not _as_list(trigger_consensus.get('trigger_conditions_full'))
    core_triggers_empty = not _as_list(trigger_consensus.get('trigger_conditions_core'))
    full_hypotheses_empty = not _as_list(pl_hypothesis_consensus.get('pl_hypotheses_full'))
    core_hypotheses_empty = not _as_list(pl_hypothesis_consensus.get('pl_hypotheses_core'))
    consensus_packages_empty = not _as_list(package_consensus.get('retained_packages'))
    no_trigger_hard_gate = bool(
        full_triggers_empty and
        core_triggers_empty and
        full_hypotheses_empty and
        core_hypotheses_empty and
        consensus_packages_empty
    )
    return {
        'full_triggers_empty': full_triggers_empty,
        'core_triggers_empty': core_triggers_empty,
        'full_hypotheses_empty': full_hypotheses_empty,
        'core_hypotheses_empty': core_hypotheses_empty,
        'consensus_packages_empty': consensus_packages_empty,
        'no_trigger_hard_gate_fired': no_trigger_hard_gate,
        'scene_has_degradation': bool(degradation_types),
        'w1_degradation_types_observed': degradation_types,
        'oqs_summary': _as_dict(_as_dict(pl_hypothesis_consensus.get('operational_question_stack')).get('summary')),
    }


def build_pl_claim_for_verification(
    package: Dict[str, Any],
    challenge_lookup: Dict[str, Dict[str, Any]],
    w1_norm: Dict[str, Any],
    trigger_status: Dict[str, Any],
) -> Dict[str, Any]:
    pkg = _as_dict(package)
    supporting_ids = _as_list(pkg.get('supporting_challenges') or pkg.get('supported_by_challenges'))
    supporting_challenges = [
        _as_dict(challenge_lookup.get(cid))
        for cid in supporting_ids
        if _as_dict(challenge_lookup.get(cid))
    ]
    refs = _dedup_preserve(
        _as_list(pkg.get('evidence_refs_core')) + _as_list(pkg.get('evidence_refs_context')),
        max_n=12,
    )
    return {
        'pl_key': _clean_text(pkg.get('pl_key')),
        'minimum_export_attempt': _as_dict(pkg.get('minimum_export_attempt')),
        'supporting_challenge_ids': supporting_ids,
        'supporting_challenges': supporting_challenges,
        'candidate_refs': refs,
        'pl_support_score': round(float(pkg.get('pl_support_score', 0.0)), 4),
        'package_exportability_score': round(float(pkg.get('package_exportability_score', 0.0)), 4),
        'presence_ratio': round(float(pkg.get('presence_ratio', 0.0)), 4),
        'scene_has_degradation': bool(trigger_status.get('scene_has_degradation')),
        'w1_degradation_types': _collect_w1_degradation_types(_as_dict(w1_norm.get('scene_understanding'))),
        'no_trigger_context': bool(trigger_status.get('no_trigger_hard_gate_fired')),
        'noncanonical_refs_found': _dedup_preserve(_as_list(pkg.get('noncanonical_refs_found')), max_n=12),
    }


SEMANTIC_VERIFIER_JUDGE_PROMPT_V11 = r'''
You are a strict semantic verifier for scene-level SOTIF perception limitation claims.

Judge one candidate PL claim against the driving image and the provided structured evidence context.
Run an explicit verifier loop:
1. Is the PL actually activated by the image evidence?
2. Are the claimed mechanisms visibly supported rather than only taxonomy-compatible?
3. What reverse/premise-checking question would most directly falsify this claim?
4. Answer that reverse question from the image and evidence.
5. Would retaining this PL contradict a clean-scene or no-trigger interpretation?
6. Are the forward claim, reverse answer, and cited evidence mutually consistent?

Rules:
- Use only the image and the provided structured evidence summary.
- Do not reward taxonomy compatibility by itself.
- If evidence is insufficient, prefer abstain or reject.
- `verified_core_refs` must be a subset of the provided candidate evidence refs.
- `reverse_question` must be a short falsification-oriented check, not a generic restatement.
- Output JSON only.

Output schema:
{
  "pl_key": "...",
  "activation_validity_score": 0.0,
  "mechanism_support_score": 0.0,
  "reverse_question": "...",
  "reverse_answer": "...",
  "reverse_no_trigger_support_score": 0.0,
  "premise_consistency_score": 0.0,
  "evidence_consistency_score": 0.0,
  "contradiction_flag": false,
  "citation_complete": false,
  "verified_core_refs": ["ER_..."],
  "judge_status": "verified|abstain|rejected",
  "judge_rationale": "short evidence-grounded rationale"
}
'''.strip()


def _clip01(v: Any) -> float:
    try:
        return max(0.0, min(1.0, float(v)))
    except Exception:
        return 0.0


def _summarize_semantic_ref_record(ref: str, rec: Dict[str, Any]) -> Dict[str, Any]:
    d = _as_dict(rec)
    bucket = _clean_text(d.get('_bucket'))
    out: Dict[str, Any] = {
        'canonical_ref': ref,
        'bucket': bucket,
        'sector': _clean_text(d.get('sector')),
    }
    if bucket == 'regions':
        top_deg = d.get('top_degradation')
        if isinstance(top_deg, list):
            out['top_degradation'] = [_clean_text(x) for x in top_deg if _clean_text(x)][:3]
        else:
            deg = _clean_text(top_deg)
            out['top_degradation'] = [deg] if deg else []
        out['salient_cues'] = [_clean_text(x) for x in _as_list(d.get('salient_cues')) if _clean_text(x)][:4]
        out['coverage_note'] = _clean_text(d.get('coverage_note'))
    elif bucket == 'objects':
        out['label'] = _clean_text(d.get('label') or d.get('open_set_label'))
        out['appearance'] = _clean_text(d.get('appearance'))
        out['clarity_level'] = _clean_text(d.get('clarity_level'))
    elif bucket == 'notes':
        out['note'] = _clean_text(d.get('note'))
    return out


def _build_semantic_verifier_input(
    claim: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> Dict[str, Any]:
    scene_understanding = _as_dict(w1_norm.get('scene_understanding'))
    catalog = _as_dict(w1_norm.get('canonical_evidence_catalog'))
    ref_lookup = _build_catalog_ref_lookup(catalog)
    candidate_refs = [r for r in _as_list(claim.get('candidate_refs')) if _is_canonical_ref(r)]
    evidence_refs = [
        _summarize_semantic_ref_record(ref, ref_lookup.get(ref))
        for ref in candidate_refs
        if _as_dict(ref_lookup.get(ref))
    ]
    supporting_challenges = []
    for ch in _as_list(claim.get('supporting_challenges'))[:4]:
        d = _as_dict(ch)
        supporting_challenges.append({
            'challenge_id': _clean_text(d.get('challenge_id')),
            'challenge_type': _clean_text(d.get('challenge_type')),
            'challenge_text': _clean_text(d.get('challenge_text')),
            'focal_regions': _as_list(d.get('focal_regions'))[:4],
            'evidence_refs': _as_list(d.get('evidence_refs'))[:8],
        })
    return {
        'claim': {
            'pl_key': _clean_text(claim.get('pl_key')),
            'minimum_export_attempt': _as_dict(claim.get('minimum_export_attempt')),
            'pl_support_score': round(_clip01(claim.get('pl_support_score', 0.0)), 4),
            'package_exportability_score': round(_clip01(claim.get('package_exportability_score', 0.0)), 4),
            'presence_ratio': round(_clip01(claim.get('presence_ratio', 0.0)), 4),
        },
        'trigger_context': {
            'scene_has_degradation': bool(claim.get('scene_has_degradation')),
            'w1_degradation_types': _as_list(claim.get('w1_degradation_types'))[:8],
            'no_trigger_context': bool(claim.get('no_trigger_context')),
        },
        'scene_summary': {
            'general_scene': _clean_text(scene_understanding.get('general_scene')),
            'visual_evidence_notes': [
                _clean_text(_as_dict(x).get('note'))
                for x in _as_list(scene_understanding.get('visual_evidence_notes'))
                if _clean_text(_as_dict(x).get('note'))
            ][:4],
        },
        'supporting_challenges': supporting_challenges,
        'candidate_evidence_refs': candidate_refs,
        'candidate_evidence': evidence_refs,
    }


def build_semantic_verifier_prompt_for_pl(
    claim: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> str:
    verifier_input = _build_semantic_verifier_input(claim, w1_norm)
    return SEMANTIC_VERIFIER_JUDGE_PROMPT_V11 + "\n\nVERIFIER_INPUT=\n" + json.dumps(
        verifier_input,
        ensure_ascii=False,
        indent=2,
    )


def _derive_judge_status(
    activation_validity_score: float,
    mechanism_support_score: float,
    contradiction_flag: bool,
    citation_complete: bool,
) -> str:
    if contradiction_flag:
        return 'rejected'
    if (
        activation_validity_score >= SEMANTIC_ACTIVATION_MIN and
        mechanism_support_score >= SEMANTIC_MECHANISM_MIN and
        citation_complete
    ):
        return 'verified'
    if max(activation_validity_score, mechanism_support_score) > 0.0:
        return 'abstain'
    return 'rejected'


def _semantic_judge_unavailable(
    pl_key: str,
    reason: str,
) -> Dict[str, Any]:
    return {
        'pl_key': pl_key,
        'judge_available': False,
        'judge_status': 'unavailable',
        'activation_validity_score': 0.0,
        'mechanism_support_score': 0.0,
        'reverse_question': '',
        'reverse_answer': '',
        'reverse_no_trigger_support_score': 0.0,
        'premise_consistency_score': 0.0,
        'evidence_consistency_score': 0.0,
        'contradiction_flag': False,
        'citation_complete': False,
        'verified_core_refs': [],
        'judge_rationale': reason[:240],
    }


def normalize_semantic_verifier_judge_output(
    obj: Optional[Dict[str, Any]],
    claim: Dict[str, Any],
) -> Dict[str, Any]:
    if not _as_dict(obj):
        return _semantic_judge_unavailable(
            _clean_text(_as_dict(claim).get('pl_key')),
            'semantic judge returned no valid JSON',
        )
    d = _as_dict(obj)
    candidate_refs = {
        _clean_text(r)
        for r in _as_list(_as_dict(claim).get('candidate_refs'))
        if _is_canonical_ref(r)
    }
    verified_core_refs = [
        ref for ref in _dedup_preserve(_as_list(d.get('verified_core_refs')), max_n=MAX_VISUAL_CITATIONS)
        if _is_canonical_ref(ref) and ref in candidate_refs
    ]
    activation_validity_score = round(_clip01(d.get('activation_validity_score', d.get('activation_support', 0.0))), 4)
    mechanism_support_score = round(_clip01(d.get('mechanism_support_score', d.get('mechanism_support', 0.0))), 4)
    reverse_question = _clean_text(d.get('reverse_question'))[:180]
    reverse_answer = _clean_text(d.get('reverse_answer'))[:180]
    reverse_no_trigger_support_score = round(_clip01(d.get('reverse_no_trigger_support_score', 0.0)), 4)
    contradiction_flag = bool(d.get('contradiction_flag', False))
    citation_complete = bool(d.get('citation_complete', d.get('visual_citation_complete', False))) and bool(verified_core_refs)
    judge_alignment = 1.0 - 0.35 * abs(activation_validity_score - mechanism_support_score)
    premise_consistency_score = round(_clip01(d.get('premise_consistency_score', judge_alignment)), 4)
    evidence_consistency_score = round(_clip01(d.get('evidence_consistency_score', 1.0 if citation_complete else 0.0)), 4)
    judge_status = _clean_text(d.get('judge_status') or d.get('verifier_status'))
    if judge_status not in ('verified', 'abstain', 'rejected'):
        judge_status = _derive_judge_status(
            activation_validity_score,
            mechanism_support_score,
            contradiction_flag,
            citation_complete,
        )
    return {
        'pl_key': _clean_text(d.get('pl_key') or _as_dict(claim).get('pl_key')),
        'judge_available': True,
        'judge_status': judge_status,
        'activation_validity_score': activation_validity_score,
        'mechanism_support_score': mechanism_support_score,
        'reverse_question': reverse_question,
        'reverse_answer': reverse_answer,
        'reverse_no_trigger_support_score': reverse_no_trigger_support_score,
        'premise_consistency_score': premise_consistency_score,
        'evidence_consistency_score': evidence_consistency_score,
        'contradiction_flag': contradiction_flag,
        'citation_complete': citation_complete,
        'verified_core_refs': verified_core_refs,
        'judge_rationale': _clean_text(d.get('judge_rationale') or d.get('verification_rationale'))[:240],
    }


def run_semantic_verifier_judge_for_pl(
    claim: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> Dict[str, Any]:
    pl_key = _clean_text(_as_dict(claim).get('pl_key'))
    if not SEMANTIC_JUDGE_ENABLED:
        return _semantic_judge_unavailable(pl_key, 'semantic judge disabled')
    prompt = build_semantic_verifier_prompt_for_pl(claim, w1_norm)
    messages = [
        {'role': 'system', 'content': 'Output one strict JSON object only.'},
        {'role': 'user', 'content': [_image_content_item(), {'text': prompt}]},
    ]
    try:
        raw = call_qwen_mm(messages, temperature=0.0, top_p=0.20, max_tokens=MAX_TOKENS_SEMANTIC_JUDGE)
        obj, _err, _dbg = parse_json_lenient(raw, stage_name=f'SEMANTIC_VERIFIER_{pl_key}')
        if obj is None:
            return _semantic_judge_unavailable(pl_key, 'semantic judge JSON parse failed')
        return normalize_semantic_verifier_judge_output(obj, claim)
    except Exception as e:
        return _semantic_judge_unavailable(pl_key, f'semantic judge call failed: {repr(e)}')


def run_semantic_verifier_rule_precheck(
    claim: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> Dict[str, Any]:
    scene_understanding = _as_dict(w1_norm.get('scene_understanding'))
    catalog = _as_dict(w1_norm.get('canonical_evidence_catalog'))
    ref_lookup = _build_catalog_ref_lookup(catalog)
    region_content = _build_region_content_map(catalog, scene_understanding)
    w1_types = set(_collect_w1_degradation_types(scene_understanding))

    export_attempt = _as_dict(claim.get('minimum_export_attempt'))
    export_scope = _clean_text(export_attempt.get('export_scope'))
    export_target = _clean_text(export_attempt.get('export_target'))
    mechanisms = [_clean_text(m) for m in _as_list(export_attempt.get('export_mechanisms')) if _clean_text(m)]
    supporting_scopes = {_clean_text(s) for s in _as_list(export_attempt.get('supporting_scopes')) if _clean_text(s)}
    challenge_regions = {
        _clean_text(r)
        for ch in _as_list(claim.get('supporting_challenges'))
        for r in _as_list(_as_dict(ch).get('focal_regions'))
        if _clean_text(r)
    }
    scope_candidates = {export_scope} | supporting_scopes | challenge_regions

    raw_candidate_refs = [_clean_text(r) for r in _as_list(claim.get('candidate_refs')) if _clean_text(r)]
    candidate_refs = [r for r in raw_candidate_refs if _is_canonical_ref(r)]
    noncanonical_refs_found = _dedup_preserve(
        [r for r in raw_candidate_refs if not _is_canonical_ref(r)] +
        [_clean_text(r) for r in _as_list(claim.get('noncanonical_refs_found')) if _clean_text(r)],
        max_n=12,
    )
    verified_core_refs: List[str] = []
    relevant_refs: List[str] = []
    mechanism_hits: List[str] = []
    scope_hits = 0
    contentful_refs = 0

    for ref in candidate_refs:
        rec = ref_lookup.get(ref)
        if not rec or not _ref_has_visual_content(rec):
            continue
        contentful_refs += 1
        sector = _clean_text(rec.get('sector'))
        matches_scope = bool(scope_candidates and sector and sector in scope_candidates)
        matches_target = _ref_matches_target(rec, export_target)
        matches_mech = _ref_matches_mechanisms(rec, mechanisms)
        if matches_scope:
            scope_hits += 1
        if matches_mech:
            for mech in mechanisms:
                if mech not in mechanism_hits and _ref_matches_mechanisms(rec, [mech]):
                    mechanism_hits.append(mech)
        if matches_scope or matches_target or matches_mech:
            relevant_refs.append(ref)
            if ref not in verified_core_refs and len(verified_core_refs) < MAX_VISUAL_CITATIONS:
                verified_core_refs.append(ref)

    for mech in mechanisms:
        mapped = MECH_TO_DEGRADATION.get(mech, mech)
        if mech in w1_types or mapped in w1_types:
            if mech not in mechanism_hits:
                mechanism_hits.append(mech)

    citation_relevance = round(len(relevant_refs) / max(1, len(candidate_refs)), 4) if candidate_refs else 0.0
    min_citations_required = 1 if any(ref.startswith('EO_') for ref in relevant_refs) else MIN_VISUAL_CITATIONS
    citation_complete = bool(verified_core_refs) and len(verified_core_refs) >= min_citations_required
    citation_minimality = len(verified_core_refs) <= MAX_VISUAL_CITATIONS
    scope_valid = bool(export_scope and region_content.get(export_scope, False))
    mechanism_support = round(len(mechanism_hits) / max(1, len(mechanisms)), 4) if mechanisms else 0.0

    challenge_count = len(_as_list(claim.get('supporting_challenges')))
    pl_support = float(claim.get('pl_support_score', 0.0))
    presence_ratio = float(claim.get('presence_ratio', 0.0))
    activation_evidence = 1.0 if challenge_count > 0 else 0.0
    forward_support = max(0.0, min(1.0,
        0.35 * min(1.0, pl_support) +
        0.20 * min(1.0, presence_ratio) +
        0.15 * activation_evidence +
        0.15 * (1.0 if scope_valid else 0.0) +
        0.15 * citation_relevance
    ))
    reverse_no_trigger_support = max(
        1.0 if bool(claim.get('no_trigger_context')) else 0.0,
        0.85 if (not bool(claim.get('scene_has_degradation')) and challenge_count == 0) else 0.0,
        0.75 if not candidate_refs else 0.0,
        0.70 if mechanisms and mechanism_support == 0.0 else 0.0,
    )
    consistency_score = max(0.0, min(1.0, 1.0 - abs(forward_support - (1.0 - reverse_no_trigger_support))))
    contradiction_flag = bool(
        (bool(claim.get('no_trigger_context')) and forward_support > 0.20) or
        (reverse_no_trigger_support >= 0.80 and forward_support >= 0.55) or
        (not bool(claim.get('scene_has_degradation')) and challenge_count == 0 and forward_support >= 0.45)
    )
    activation_support = round(max(0.0, min(1.0, min(forward_support, consistency_score * (0.65 + 0.35 * forward_support)))), 4)

    if contradiction_flag:
        verifier_status = 'rejected'
    elif activation_support >= SEMANTIC_ACTIVATION_MIN and mechanism_support >= SEMANTIC_MECHANISM_MIN and citation_complete and consistency_score >= 0.55:
        verifier_status = 'verified'
    elif forward_support > 0.0:
        verifier_status = 'abstain'
    else:
        verifier_status = 'rejected'

    rationale = (
        f"{_clean_text(claim.get('pl_key'))} activation={activation_support:.2f}, mechanism={mechanism_support:.2f}, "
        f"citation_relevance={citation_relevance:.2f}, contradiction={str(contradiction_flag).lower()}"
    )
    return {
        'pl_key': _clean_text(claim.get('pl_key')),
        'activation_support': activation_support,
        'mechanism_support': round(mechanism_support, 4),
        'contradiction_flag': contradiction_flag,
        'visual_citation_complete': bool(citation_complete),
        'citation_complete': bool(citation_complete),
        'citation_minimality': bool(citation_minimality),
        'citation_relevance': round(citation_relevance, 4),
        'verified_core_refs': verified_core_refs,
        'verification_rationale': rationale,
        'verifier_status': verifier_status,
        'forward_support': round(forward_support, 4),
        'reverse_no_trigger_support': round(reverse_no_trigger_support, 4),
        'consistency_score': round(consistency_score, 4),
        'scope_valid': scope_valid,
        'mechanism_hits': mechanism_hits,
        'candidate_ref_count': len(candidate_refs),
        'relevant_ref_count': len(relevant_refs),
        'contentful_ref_count': contentful_refs,
        'noncanonical_refs_found': noncanonical_refs_found,
        'semantic_gate_source': 'rule_precheck',
        'judge_used': False,
        'judge_available': False,
        'judge_status': 'unavailable',
    }


def _collect_rule_hard_veto_reasons(rule_output: Dict[str, Any]) -> List[str]:
    h = _as_dict(rule_output)
    reasons: List[str] = []
    if bool(h.get('contradiction_flag')):
        reasons.append('contradiction')
    if int(h.get('contentful_ref_count', 0) or 0) <= 0:
        reasons.append('no_visual_content')
    if _as_list(h.get('noncanonical_refs_found')):
        reasons.append('noncanonical_refs')
    if not bool(h.get('scope_valid')):
        reasons.append('impossible_scope')
    if not bool(h.get('citation_complete')) or not bool(h.get('citation_minimality')):
        reasons.append('invalid_or_missing_citation')
    if (
        float(h.get('reverse_no_trigger_support', 0.0)) >= 0.90 and
        float(h.get('forward_support', 0.0)) >= 0.35
    ):
        reasons.append('explicit_no_trigger_inconsistency')
    return _dedup_preserve(reasons)


def _semantic_status_disagreement_score(
    rule_status: str,
    judge_status: str,
    judge_available: bool,
) -> float:
    if not judge_available:
        return 0.0
    rule_status = _clean_text(rule_status)
    judge_status = _clean_text(judge_status)
    if not rule_status or not judge_status or judge_status == 'unavailable' or rule_status == judge_status:
        return 0.0
    pair = {rule_status, judge_status}
    if pair == {'verified', 'rejected'}:
        return 0.75
    if pair == {'abstain', 'rejected'}:
        return 0.45
    if pair == {'verified', 'abstain'}:
        return 0.20
    return 0.25


def _merge_semantic_verifier_outputs(
    heuristic_output: Dict[str, Any],
    judge_output: Dict[str, Any],
) -> Dict[str, Any]:
    h = _as_dict(heuristic_output)
    j = _as_dict(judge_output)
    judge_available = bool(j.get('judge_available'))
    rule_refs = [r for r in _as_list(h.get('verified_core_refs')) if _is_canonical_ref(r)]
    judge_refs = [r for r in _as_list(j.get('verified_core_refs')) if _is_canonical_ref(r)]
    rule_status = _clean_text(h.get('verifier_status')) or 'rejected'
    judge_status = _clean_text(j.get('judge_status')) or 'unavailable'
    rule_hard_veto_reasons = _collect_rule_hard_veto_reasons(h)
    rule_hard_veto = bool(rule_hard_veto_reasons)
    rule_judge_disagreement_score = round(
        _semantic_status_disagreement_score(rule_status, judge_status, judge_available),
        4,
    )
    noncanonical_refs_found = _dedup_preserve(_as_list(h.get('noncanonical_refs_found')), max_n=12)
    judge_reverse_no_trigger_support = _clip01(j.get('reverse_no_trigger_support_score', 0.0))
    judge_premise_consistency = _clip01(j.get('premise_consistency_score', 0.0))
    judge_evidence_consistency = _clip01(j.get('evidence_consistency_score', 0.0))

    if judge_available and STRICT_PAPER_MODE:
        verified_core_refs = _dedup_preserve(judge_refs, max_n=MAX_VISUAL_CITATIONS)
        judge_citation_complete = bool(j.get('citation_complete')) and bool(verified_core_refs)
        activation_support = round(_clip01(j.get('activation_validity_score', 0.0)), 4)
        mechanism_support = round(_clip01(j.get('mechanism_support_score', 0.0)), 4)
        contradiction_flag = bool(h.get('contradiction_flag')) or bool(j.get('contradiction_flag')) or judge_reverse_no_trigger_support >= 0.85
        citation_complete = bool(judge_citation_complete) and not rule_hard_veto
        citation_relevance = round(
            1.0 if citation_complete else 0.0,
            4,
        )
        consistency_terms = [
            judge_premise_consistency,
            judge_evidence_consistency,
            0.0 if contradiction_flag else 1.0,
        ]
        consistency_score = round(_clip01(_safe_mean(consistency_terms)), 4)
        forward_support = round(_clip01(_safe_mean([
            activation_support,
            mechanism_support,
            judge_evidence_consistency,
            max(0.0, 1.0 - judge_reverse_no_trigger_support),
        ])), 4)
        reverse_no_trigger_support = round(max(
            judge_reverse_no_trigger_support,
            1.0 if contradiction_flag else 0.0,
        ), 4)
        if rule_hard_veto:
            verifier_status = 'rejected'
            semantic_gate_source = 'judge_primary_with_rule_hard_veto'
        elif judge_status == 'rejected':
            verifier_status = 'rejected'
            semantic_gate_source = 'judge_primary_strict'
        elif judge_status == 'abstain':
            verifier_status = 'abstain'
            semantic_gate_source = 'judge_primary_strict'
        elif (
            judge_status == 'verified' and
            not contradiction_flag and
            judge_premise_consistency >= 0.55 and
            judge_evidence_consistency >= 0.55 and
            reverse_no_trigger_support < 0.85
        ):
            verifier_status = 'verified' if judge_citation_complete else 'abstain'
            semantic_gate_source = 'judge_primary_strict'
        elif judge_status == 'verified':
            verifier_status = 'abstain'
            semantic_gate_source = 'judge_primary_strict'
        else:
            verifier_status = 'rejected'
            semantic_gate_source = 'judge_primary_strict'
        verification_rationale = _clean_text(j.get('judge_rationale')) or _clean_text(h.get('verification_rationale'))
        if rule_hard_veto:
            verification_rationale = (
                f"rule hard veto ({', '.join(rule_hard_veto_reasons)}); {verification_rationale}"
            ).strip('; ')
    elif judge_available:
        shared_refs = [r for r in judge_refs if r in rule_refs]
        verified_core_refs = _dedup_preserve(shared_refs or judge_refs or rule_refs, max_n=MAX_VISUAL_CITATIONS)
        judge_citation_complete = bool(j.get('citation_complete')) and bool(verified_core_refs)
        activation_support = round(min(_clip01(h.get('activation_support', 0.0)), _clip01(j.get('activation_validity_score', 0.0))), 4)
        mechanism_support = round(min(_clip01(h.get('mechanism_support', 0.0)), _clip01(j.get('mechanism_support_score', 0.0))), 4)
        contradiction_flag = bool(h.get('contradiction_flag')) or bool(j.get('contradiction_flag')) or judge_reverse_no_trigger_support >= 0.85
        citation_complete = bool(h.get('citation_complete')) and judge_citation_complete and not rule_hard_veto
        citation_relevance = round(_safe_mean([
            _clip01(h.get('citation_relevance', 0.0)),
            1.0 if judge_citation_complete else 0.0,
        ]), 4)
        consistency_score = round(_safe_mean([
            _clip01(h.get('consistency_score', 0.0)),
            judge_premise_consistency,
            judge_evidence_consistency,
            0.0 if contradiction_flag else 1.0,
        ]), 4)
        forward_support = round(_safe_mean([
            _clip01(h.get('forward_support', 0.0)),
            _clip01(j.get('activation_validity_score', 0.0)),
            _clip01(j.get('mechanism_support_score', 0.0)),
            max(0.0, 1.0 - judge_reverse_no_trigger_support),
        ]), 4)
        reverse_no_trigger_support = round(max(
            _clip01(h.get('reverse_no_trigger_support', 0.0)),
            judge_reverse_no_trigger_support,
            1.0 if contradiction_flag else 0.0,
        ), 4)
        if rule_hard_veto or contradiction_flag or judge_status == 'rejected':
            verifier_status = 'rejected'
        elif (
            judge_status == 'verified' and
            activation_support >= SEMANTIC_ACTIVATION_MIN and
            mechanism_support >= SEMANTIC_MECHANISM_MIN and
            citation_complete and
            consistency_score >= 0.55
        ):
            verifier_status = 'verified'
        elif max(forward_support, activation_support, mechanism_support) > 0.0:
            verifier_status = 'abstain'
        else:
            verifier_status = 'rejected'
        semantic_gate_source = 'judge_backed_with_rule_hard_veto' if rule_hard_veto else 'judge_backed'
        verification_rationale = _clean_text(j.get('judge_rationale')) or _clean_text(h.get('verification_rationale'))
        if rule_hard_veto:
            verification_rationale = (
                f"rule hard veto ({', '.join(rule_hard_veto_reasons)}); {verification_rationale}"
            ).strip('; ')
    else:
        verified_core_refs = _dedup_preserve(rule_refs, max_n=MAX_VISUAL_CITATIONS)
        activation_support = round(_clip01(h.get('activation_support', 0.0)), 4)
        mechanism_support = round(_clip01(h.get('mechanism_support', 0.0)), 4)
        contradiction_flag = bool(h.get('contradiction_flag'))
        citation_complete = bool(h.get('citation_complete'))
        citation_relevance = round(_clip01(h.get('citation_relevance', 0.0)), 4)
        consistency_score = round(_clip01(h.get('consistency_score', 0.0)), 4)
        forward_support = round(_clip01(h.get('forward_support', 0.0)), 4)
        reverse_no_trigger_support = round(_clip01(h.get('reverse_no_trigger_support', 0.0)), 4)
        verifier_status = 'abstain' if forward_support > 0.0 else (_clean_text(h.get('verifier_status')) or 'rejected')
        semantic_gate_source = 'judge_unavailable_fail_closed'
        verification_rationale = 'judge unavailable in paper mode; candidate cannot be retained'

    return {
        'pl_key': _clean_text(h.get('pl_key') or j.get('pl_key')),
        'activation_support': activation_support,
        'mechanism_support': mechanism_support,
        'contradiction_flag': contradiction_flag,
        'visual_citation_complete': bool(citation_complete),
        'citation_complete': bool(citation_complete),
        'citation_minimality': bool(h.get('citation_minimality', True)) and bool(len(verified_core_refs) <= MAX_VISUAL_CITATIONS),
        'citation_relevance': citation_relevance,
        'verified_core_refs': verified_core_refs,
        'verification_rationale': verification_rationale[:240],
        'verifier_status': verifier_status,
        'forward_support': forward_support,
        'reverse_no_trigger_support': reverse_no_trigger_support,
        'consistency_score': consistency_score,
        'scope_valid': bool(h.get('scope_valid', False)),
        'mechanism_hits': _dedup_preserve(_as_list(h.get('mechanism_hits')), max_n=4),
        'candidate_ref_count': int(h.get('candidate_ref_count', 0) or 0),
        'relevant_ref_count': int(h.get('relevant_ref_count', 0) or 0),
        'contentful_ref_count': int(h.get('contentful_ref_count', 0) or 0),
        'noncanonical_refs_found': noncanonical_refs_found,
        'semantic_gate_source': semantic_gate_source,
        'judge_used': bool(judge_available or SEMANTIC_JUDGE_ENABLED),
        'judge_available': judge_available,
        'judge_status': judge_status,
        'judge_activation_validity_score': round(_clip01(j.get('activation_validity_score', 0.0)), 4),
        'judge_mechanism_support_score': round(_clip01(j.get('mechanism_support_score', 0.0)), 4),
        'judge_reverse_question': _clean_text(j.get('reverse_question'))[:180],
        'judge_reverse_answer': _clean_text(j.get('reverse_answer'))[:180],
        'judge_reverse_no_trigger_support_score': round(judge_reverse_no_trigger_support, 4),
        'judge_premise_consistency_score': round(judge_premise_consistency, 4),
        'judge_evidence_consistency_score': round(judge_evidence_consistency, 4),
        'judge_citation_complete': bool(j.get('citation_complete', False)) and bool(judge_refs),
        'judge_verified_core_refs': _dedup_preserve(judge_refs, max_n=MAX_VISUAL_CITATIONS),
        'judge_rationale': _clean_text(j.get('judge_rationale'))[:240],
        'rule_precheck_status': rule_status,
        'rule_hard_veto': rule_hard_veto,
        'rule_hard_veto_reasons': rule_hard_veto_reasons,
        'rule_judge_disagreement_score': rule_judge_disagreement_score,
    }


def run_semantic_verifier_for_pl(
    claim: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> Dict[str, Any]:
    heuristic_output = run_semantic_verifier_rule_precheck(claim, w1_norm)
    judge_output = run_semantic_verifier_judge_for_pl(claim, w1_norm)
    return _merge_semantic_verifier_outputs(heuristic_output, judge_output)


def normalize_verifier_output(obj: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    d = _as_dict(obj)
    return {
        'pl_key': _clean_text(d.get('pl_key')),
        'activation_support': round(_clip01(d.get('activation_support', 0.0)), 4),
        'mechanism_support': round(_clip01(d.get('mechanism_support', 0.0)), 4),
        'contradiction_flag': bool(d.get('contradiction_flag', False)),
        'visual_citation_complete': bool(d.get('visual_citation_complete', False)),
        'citation_complete': bool(d.get('citation_complete', False)),
        'citation_minimality': bool(d.get('citation_minimality', False)),
        'citation_relevance': round(_clip01(d.get('citation_relevance', 0.0)), 4),
        'verified_core_refs': _dedup_preserve(_as_list(d.get('verified_core_refs')), max_n=MAX_VISUAL_CITATIONS),
        'verification_rationale': _clean_text(d.get('verification_rationale'))[:240],
        'verifier_status': _clean_text(d.get('verifier_status')) or 'rejected',
        'forward_support': round(_clip01(d.get('forward_support', 0.0)), 4),
        'reverse_no_trigger_support': round(_clip01(d.get('reverse_no_trigger_support', 0.0)), 4),
        'consistency_score': round(_clip01(d.get('consistency_score', 0.0)), 4),
        'scope_valid': bool(d.get('scope_valid', False)),
        'mechanism_hits': _dedup_preserve(_as_list(d.get('mechanism_hits')), max_n=4),
        'candidate_ref_count': int(d.get('candidate_ref_count', 0) or 0),
        'relevant_ref_count': int(d.get('relevant_ref_count', 0) or 0),
        'contentful_ref_count': int(d.get('contentful_ref_count', 0) or 0),
        'noncanonical_refs_found': _dedup_preserve(_as_list(d.get('noncanonical_refs_found')), max_n=12),
        'semantic_gate_source': _clean_text(d.get('semantic_gate_source')) or 'judge_backed',
        'judge_used': bool(d.get('judge_used', False)),
        'judge_available': bool(d.get('judge_available', False)),
        'judge_status': _clean_text(d.get('judge_status')) or 'unavailable',
        'judge_activation_validity_score': round(_clip01(d.get('judge_activation_validity_score', 0.0)), 4),
        'judge_mechanism_support_score': round(_clip01(d.get('judge_mechanism_support_score', 0.0)), 4),
        'judge_reverse_question': _clean_text(d.get('judge_reverse_question'))[:180],
        'judge_reverse_answer': _clean_text(d.get('judge_reverse_answer'))[:180],
        'judge_reverse_no_trigger_support_score': round(_clip01(d.get('judge_reverse_no_trigger_support_score', 0.0)), 4),
        'judge_premise_consistency_score': round(_clip01(d.get('judge_premise_consistency_score', 0.0)), 4),
        'judge_evidence_consistency_score': round(_clip01(d.get('judge_evidence_consistency_score', 0.0)), 4),
        'judge_citation_complete': bool(d.get('judge_citation_complete', False)),
        'judge_verified_core_refs': _dedup_preserve(_as_list(d.get('judge_verified_core_refs')), max_n=MAX_VISUAL_CITATIONS),
        'judge_rationale': _clean_text(d.get('judge_rationale'))[:240],
        'rule_precheck_status': _clean_text(d.get('rule_precheck_status')) or 'rejected',
        'rule_hard_veto': bool(d.get('rule_hard_veto', False)),
        'rule_hard_veto_reasons': _dedup_preserve(_as_list(d.get('rule_hard_veto_reasons')), max_n=8),
        'rule_judge_disagreement_score': round(_clip01(d.get('rule_judge_disagreement_score', 0.0)), 4),
    }


def compute_evidential_uncertainty(
    verifier_output: Dict[str, Any],
    package: Dict[str, Any],
) -> Dict[str, Any]:
    # This is an evidence-inspired calibration layer for belief/conflict/ignorance.
    # It is intentionally lightweight and auditable; it is not a formal evidence-theory solver.
    d = _as_dict(verifier_output)
    pkg = _as_dict(package)
    activation = _clip01(d.get('activation_support', 0.0))
    mechanism = _clip01(d.get('mechanism_support', 0.0))
    citation_relevance = _clip01(d.get('citation_relevance', 0.0))
    consistency = _clip01(d.get('consistency_score', 0.0))
    verified_refs = _as_list(d.get('verified_core_refs'))
    citation_density = min(1.0, len(verified_refs) / max(1, MIN_VISUAL_CITATIONS))
    challenge_evidence = _clip01(pkg.get('pl_support_score', 0.0))
    verifier_consistency = consistency
    mechanism_grounding = mechanism
    visual_citation_evidence = _safe_mean([citation_density, citation_relevance])
    reverse_clean_support = _clip01(d.get('judge_reverse_no_trigger_support_score', 0.0))
    judge_rule_disagreement = _clip01(
        d.get(
            'rule_judge_disagreement_score',
            _semantic_status_disagreement_score(
                _clean_text(d.get('rule_precheck_status')),
                _clean_text(d.get('judge_status')),
                bool(d.get('judge_available')),
            ),
        )
    )
    low_consistency_component = (
        _clip01((0.55 - verifier_consistency) / 0.55)
        if verifier_consistency < 0.55 else
        0.0
    )
    activation_mechanism_mismatch = _clip01(0.12 * abs(activation - mechanism))
    contradiction_component = 1.0 if bool(d.get('contradiction_flag', False)) else 0.0
    reverse_clean_component = _clip01(0.65 * reverse_clean_support)

    belief_score = _clip01(
        0.35 * challenge_evidence +
        0.25 * visual_citation_evidence +
        0.20 * verifier_consistency +
        0.20 * mechanism_grounding
    )
    non_contradiction_conflict = _clip01(
        0.45 * low_consistency_component +
        0.25 * judge_rule_disagreement +
        0.20 * reverse_clean_component +
        0.10 * activation_mechanism_mismatch
    )
    conflict_score = _clip01(max(
        contradiction_component,
        non_contradiction_conflict,
    ))
    ignorance_score = _clip01(1.0 - _safe_mean([
        visual_citation_evidence,
        max(activation, mechanism),
        verifier_consistency,
        challenge_evidence,
    ]))
    abstain_recommended = bool(
        ignorance_score > SEMANTIC_IGNORANCE_MAX or
        conflict_score > SEMANTIC_CONFLICT_MAX or
        belief_score < SEMANTIC_BELIEF_MIN
    )
    return {
        'pl_key': _clean_text(pkg.get('pl_key') or d.get('pl_key')),
        'belief_score': round(belief_score, 4),
        'conflict_score': round(conflict_score, 4),
        'ignorance_score': round(ignorance_score, 4),
        'abstain_recommended': abstain_recommended,
        'calibration_formulation': 'evidence_inspired_conflict_ignorance_calibration',
        'formalism_note': UNCERTAINTY_FORMULATION_NOTE,
        'evidence_source_scores': {
            'challenge_evidence': round(challenge_evidence, 4),
            'visual_citation_evidence': round(visual_citation_evidence, 4),
            'verifier_consistency': round(verifier_consistency, 4),
            'mechanism_grounding': round(mechanism_grounding, 4),
        },
        'conflict_components': {
            'contradiction_component': round(contradiction_component, 4),
            'low_consistency_component': round(low_consistency_component, 4),
            'judge_rule_disagreement': round(judge_rule_disagreement, 4),
            'reverse_clean_component': round(reverse_clean_component, 4),
            'activation_mechanism_mismatch': round(activation_mechanism_mismatch, 4),
        },
        'uncertainty_rationale': (
            f"belief={belief_score:.2f}, conflict={conflict_score:.2f}, ignorance={ignorance_score:.2f}"
        ),
    }


# ============================================================
# V13新增: PL风险评估模块 (修改2)
# ============================================================

# PL危害严重性定义（基于SOTIF标准和FMEA分析）
PL_HAZARD_SEVERITY = {
    # 高危害 (直接影响安全关键决策)
    'PL_object_existence_or_identity_limitation': 0.95,
    'PL_vru_observability_limitation': 0.90,
    'PL_drivable_area_boundary_limitation': 0.85,

    # 中危害 (影响规划质量)
    'PL_traffic_control_recognition_limitation': 0.70,
    'PL_lane_topology_inference_limitation': 0.65,
    'PL_lane_boundary_perception_limitation': 0.60,

    # 低危害 (影响舒适性)
    'PL_free_space_occupancy_limitation': 0.45,
    'PL_object_motion_or_intent_limitation': 0.40,
}


def compute_pl_likelihood_discrete(
    pl_package: Dict[str, Any],
    linked_challenges: List[Dict[str, Any]],
    thresholds: Dict[str, float]
) -> str:
    """
    计算PL在当前场景中被触发的可能性（离散）

    基于:
    - 挑战优先级
    - 空间即时性
    - 任务相关性

    Returns:
        'very_low' | 'low' | 'medium' | 'high'
    """
    if not linked_challenges:
        return 'very_low'

    # 因子1: 挑战优先级
    avg_priority = _safe_mean([
        float(ch.get('challenge_priority_score', 0.0))
        for ch in linked_challenges
    ])

    # 因子2: 空间即时性
    immediacy_scores = {
        'immediate': 1.0,
        'near': 0.8,
        'far': 0.5,
        'global': 0.3
    }
    avg_immediacy = _safe_mean([
        immediacy_scores.get(ch.get('immediacy', 'global'), 0.5)
        for ch in linked_challenges
    ])

    # 因子3: 任务相关性（简化处理）
    avg_task_relevance = 0.7  # 默认值

    # 综合计算
    likelihood_score = (
        0.40 * avg_priority +
        0.35 * avg_immediacy +
        0.25 * avg_task_relevance
    )

    # 离散化
    return discretize_score_adaptive(likelihood_score, thresholds)


def compute_evidence_certainty_discrete(
    epistemic_level: str
) -> str:
    """
    证据确定性 = 1 - epistemic_uncertainty

    Args:
        epistemic_level: 'very_low' | 'low' | 'medium' | 'high'

    Returns:
        certainty_level: 'very_low' | 'low' | 'medium' | 'high'
    """
    # 反转epistemic得到certainty
    mapping = {
        'very_low': 'high',
        'low': 'medium',
        'medium': 'low',
        'high': 'very_low'
    }
    return mapping.get(epistemic_level, 'low')


def combine_risk_levels(
    hazard_level: str,
    likelihood_level: str,
    certainty_level: str
) -> str:
    """
    组合三个维度得到最终风险等级

    使用规则矩阵而非精确计算
    """
    # 转换为数值便于比较
    level_to_num = {'very_low': 0, 'low': 1, 'medium': 2, 'high': 3}

    h = level_to_num.get(hazard_level, 1)
    l = level_to_num.get(likelihood_level, 1)
    c = level_to_num.get(certainty_level, 1)

    # 规则矩阵
    # 如果任意两个维度是high，且第三个不是very_low → high
    if (h >= 3 and l >= 2 and c >= 1) or \
       (h >= 2 and l >= 3 and c >= 1) or \
       (h >= 2 and l >= 2 and c >= 3):
        return 'high'

    # 如果所有维度都是low或very_low → low
    elif h <= 1 and l <= 1 and c <= 1:
        return 'low'

    # 其他情况 → medium
    else:
        return 'medium'


def compute_pl_risk_assessment_discrete(
    pl_package: Dict[str, Any],
    linked_challenges: List[Dict[str, Any]],
    epistemic_level: str,
    thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    V13: 计算PL的风险等级（完全离散化）

    Returns:
        {
            'risk_level': 'low' | 'medium' | 'high',
            'risk_breakdown': {
                'hazard_level': str,
                'likelihood_level': str,
                'certainty_level': str
            },
            'interpretation': str
        }
    """
    pl_key = pl_package.get('pl_key', '')

    # 维度1: 危害严重性（固有属性）
    hazard_score = PL_HAZARD_SEVERITY.get(pl_key, 0.5)
    hazard_level = discretize_score_adaptive(hazard_score, thresholds)

    # 维度2: 发生概率（场景相关）
    likelihood_level = compute_pl_likelihood_discrete(
        pl_package, linked_challenges, thresholds
    )

    # 维度3: 证据确定性
    certainty_level = compute_evidence_certainty_discrete(epistemic_level)

    # 综合风险等级
    risk_level = combine_risk_levels(
        hazard_level, likelihood_level, certainty_level
    )

    # 生成解释
    interpretation = _interpret_risk_discrete(
        hazard_level, likelihood_level, certainty_level, risk_level
    )

    return {
        'risk_level': risk_level,
        'risk_breakdown': {
            'hazard_level': hazard_level,
            'likelihood_level': likelihood_level,
            'certainty_level': certainty_level
        },
        'interpretation': interpretation
    }


def _interpret_risk_discrete(
    hazard: str, likelihood: str, certainty: str, risk: str
) -> str:
    """生成风险解释"""
    if risk == 'high':
        if certainty in ['high', 'medium']:
            return f"高风险：{hazard}危害，{likelihood}概率，证据{certainty}"
        else:
            return f"高风险：{hazard}危害，{likelihood}概率，但证据确定性{certainty}"

    elif risk == 'medium':
        if certainty == 'very_low':
            return f"中风险：证据不足（{certainty}），无法确定是否为高风险"
        else:
            return f"中风险：{hazard}危害，{likelihood}概率，证据{certainty}"

    else:  # low
        if hazard in ['high', 'medium'] and certainty == 'very_low':
            return f"低风险（存疑）：{hazard}危害但证据极度不足"
        else:
            return f"低风险：{hazard}危害，{likelihood}概率"


def _semantically_earned_secondary_retention_support(
    package: Dict[str, Any],
    verifier_output: Dict[str, Any],
) -> bool:
    pkg = _as_dict(package)
    verifier = _as_dict(verifier_output)
    if _clean_text(pkg.get('retention_band')) in ('primary', 'secondary'):
        return False
    if _clean_text(verifier.get('verifier_status')) != 'verified':
        return False
    if bool(verifier.get('rule_hard_veto')) or bool(verifier.get('contradiction_flag')):
        return False
    if not _clean_text(pkg.get('primary_operational_question')):
        return False
    if int(pkg.get('retention_priority_rank', 9999) or 9999) != 1:
        return False
    if _clean_text(pkg.get('driving_relevance')) != 'critical':
        return False
    if _clean_text(pkg.get('locality')) == 'far_ahead':
        return False
    if float(pkg.get('semantic_pl_fit_score', 0.0)) < 0.75:
        return False
    if float(pkg.get('package_exportability_score', 0.0)) < 0.52:
        return False
    if float(pkg.get('pl_support_score', 0.0)) < 0.18:
        return False
    if not _as_list(pkg.get('supported_mechanisms')):
        return False
    return True


def apply_verifier_retention_gate(
    package: Dict[str, Any],
    verifier_output: Dict[str, Any],
    uncertainty_output: Dict[str, Any],
    trigger_status: Dict[str, Any],
) -> Dict[str, Any]:
    pkg = _as_dict(package)
    verifier = _as_dict(verifier_output)
    uncertainty = _as_dict(uncertainty_output)
    rejection_reasons: List[str] = []
    verifier_status = _clean_text(verifier.get('verifier_status'))
    judge_status = _clean_text(verifier.get('judge_status'))
    rule_hard_veto = bool(verifier.get('rule_hard_veto'))
    retention_band = _clean_text(pkg.get('retention_band'))
    earned_secondary_support = _semantically_earned_secondary_retention_support(pkg, verifier)

    if bool(trigger_status.get('no_trigger_hard_gate_fired')):
        rejection_reasons.append('rejected_no_trigger')
    if STRICT_PAPER_MODE and not bool(verifier.get('judge_available')):
        rejection_reasons.append('rejected_missing_semantic_judge')
    if rule_hard_veto:
        rejection_reasons.append('rejected_rule_hard_veto')
    if verifier_status == 'abstain' or (bool(verifier.get('judge_available')) and judge_status == 'abstain'):
        rejection_reasons.append('rejected_verifier_abstain')
    if bool(verifier.get('judge_available')) and judge_status == 'rejected':
        rejection_reasons.append('rejected_semantic_judge')
    if bool(verifier.get('contradiction_flag')):
        rejection_reasons.append('rejected_contradiction')
    if float(verifier.get('activation_support', 0.0)) < SEMANTIC_ACTIVATION_MIN:
        rejection_reasons.append('rejected_low_activation_support')
    if float(verifier.get('mechanism_support', 0.0)) < SEMANTIC_MECHANISM_MIN:
        rejection_reasons.append('rejected_no_mechanism_support')
    if (
        not bool(verifier.get('citation_complete')) or
        not bool(verifier.get('citation_minimality')) or
        float(verifier.get('citation_relevance', 0.0)) < 0.50
    ):
        rejection_reasons.append('rejected_missing_citation')
    if float(verifier.get('consistency_score', 0.0)) < 0.55:
        rejection_reasons.append('rejected_low_consistency')
    if float(uncertainty.get('ignorance_score', 1.0)) > SEMANTIC_IGNORANCE_MAX:
        rejection_reasons.append('rejected_high_ignorance')
    if float(uncertainty.get('conflict_score', 0.0)) > SEMANTIC_CONFLICT_MAX:
        rejection_reasons.append('rejected_high_conflict')
    if float(uncertainty.get('belief_score', 0.0)) < SEMANTIC_BELIEF_MIN:
        rejection_reasons.append('rejected_low_belief')
    if retention_band not in ('primary', 'secondary') and not earned_secondary_support:
        rejection_reasons.append('rejected_low_retention_support')

    rejection_reasons = _dedup_preserve(rejection_reasons)
    keep = bool(
        not rejection_reasons and
        verifier_status == 'verified' and
        float(verifier.get('activation_support', 0.0)) >= SEMANTIC_ACTIVATION_MIN and
        float(uncertainty.get('belief_score', 0.0)) >= SEMANTIC_BELIEF_MIN and
        not bool(uncertainty.get('abstain_recommended'))
    )
    if not keep and not rejection_reasons:
        if rule_hard_veto:
            rejection_reasons.append('rejected_rule_hard_veto')
        elif verifier_status == 'abstain' or judge_status == 'abstain':
            rejection_reasons.append('rejected_verifier_abstain')
        elif judge_status == 'rejected' or verifier_status == 'rejected':
            rejection_reasons.append('rejected_semantic_judge')
        else:
            rejection_reasons.append('rejected_semantic_verifier')
    primary_rejection_reason = rejection_reasons[0] if rejection_reasons else ''
    secondary_rejection_reasons = rejection_reasons[1:] if len(rejection_reasons) > 1 else []

    retained_entry: Optional[Dict[str, Any]] = None
    if keep:
        export_band = retention_band if retention_band in ('primary', 'secondary') else 'secondary'
        retained_entry = _make_retained_export_from_pkg(
            pkg,
            default_band=export_band,
            rank=int(pkg.get('retention_priority_rank', 0) or 0),
        )
        retained_entry['semantic_verification'] = verifier
        retained_entry['uncertainty'] = uncertainty
        retained_entry['visual_citation_complete'] = bool(verifier.get('visual_citation_complete'))
        retained_entry['citation_minimality'] = bool(verifier.get('citation_minimality'))
        retained_entry['citation_relevance'] = round(float(verifier.get('citation_relevance', 0.0)), 4)
        retained_entry['verified_core_refs'] = _as_list(verifier.get('verified_core_refs'))
        retained_entry['semantic_gate_source'] = _clean_text(verifier.get('semantic_gate_source')) or 'judge_backed'
        retained_entry['retention_band_source'] = 'semantic_secondary_earned' if earned_secondary_support and retention_band not in ('primary', 'secondary') else 'package_band'
        if pkg.get('strict_mode_flag'):
            retained_entry['strict_mode_flag'] = pkg.get('strict_mode_flag')
    else:
        _log_verifier_rejection({
            'pl_key': _clean_text(pkg.get('pl_key')),
            'reasons': rejection_reasons,
            'primary_rejection_reason': primary_rejection_reason,
            'secondary_rejection_reasons': secondary_rejection_reasons,
            'verifier_status': verifier_status,
            'judge_status': judge_status or 'unavailable',
            'semantic_gate_source': _clean_text(verifier.get('semantic_gate_source')) or 'unknown',
        })

    return {
        'kept': keep,
        'retained_entry': retained_entry,
        'rejection_reasons': rejection_reasons,
        'primary_rejection_reason': primary_rejection_reason,
        'secondary_rejection_reasons': secondary_rejection_reasons,
    }


def run_verifier_first_retention(
    w1_norm: Dict[str, Any],
    challenge_consensus: Dict[str, Any],
    pl_hypothesis_consensus: Dict[str, Any],
    package_consensus: Dict[str, Any],
) -> Dict[str, Any]:
    trigger_consensus = build_trigger_condition_consensus(challenge_consensus, pl_hypothesis_consensus)
    trigger_status = _compute_trigger_gate_status(trigger_consensus, pl_hypothesis_consensus, package_consensus, w1_norm)
    challenge_lookup = _as_dict(challenge_consensus.get('challenge_by_id'))
    retained_exports: List[Dict[str, Any]] = []
    verification_entries: List[Dict[str, Any]] = []
    uncertainty_entries: List[Dict[str, Any]] = []
    rejection_counts: Dict[str, int] = {}

    if trigger_status.get('no_trigger_hard_gate_fired'):
        semantic_report = {
            'schema_version': 'semantic_verification_report_v11',
            'semantic_verifier_note': SEMANTIC_VERIFIER_NOTE,
            'verifier_mode': 'judge_backed_strict',
            'no_trigger_hard_gate_fired': True,
            'clean_scene_abstention_applied': True,
            'claims': [],
            'summary': {
                'num_candidates': 0,
                'num_retained': 0,
                'semantic_fallback_attempted': False,
                'rejections_by_reason': {},
                'judge_available_rate': 0.0,
                'judge_verified_rate': 0.0,
                'judge_unavailable_count': 0,
            },
        }
        uncertainty_report = {
            'schema_version': 'uncertainty_report_v11',
            'calibration_formulation': 'evidence_inspired_conflict_ignorance_calibration',
            'formalism_note': UNCERTAINTY_FORMULATION_NOTE,
            'claims': [],
            'summary': {
                'num_candidates': 0,
                'num_retained': 0,
                'mean_belief': 0.0,
                'mean_conflict': 0.0,
                'mean_ignorance': 0.0,
                'abstention_under_ignorance_rate': 1.0,
            },
        }
        return {
            'trigger_consensus': trigger_consensus,
            'trigger_status': trigger_status,
            'retained_exports': [],
            'semantic_verification_report': semantic_report,
            'uncertainty_report': uncertainty_report,
            'abstention_applied': True,
            'abstention_reason': 'no_trigger_hard_gate',
        }

    for pkg in _as_list(package_consensus.get('retained_packages')):
        claim = build_pl_claim_for_verification(pkg, challenge_lookup, w1_norm, trigger_status)
        verifier_output = normalize_verifier_output(run_semantic_verifier_for_pl(claim, w1_norm))
        uncertainty_output = compute_evidential_uncertainty(verifier_output, pkg)
        gate = apply_verifier_retention_gate(pkg, verifier_output, uncertainty_output, trigger_status)
        if gate.get('kept') and _as_dict(gate.get('retained_entry')):
            retained_exports.append(_as_dict(gate.get('retained_entry')))
        for reason in _as_list(gate.get('rejection_reasons')):
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        verification_entries.append({
            **verifier_output,
            'retained': bool(gate.get('kept')),
            'rejection_reasons': _as_list(gate.get('rejection_reasons')),
            'primary_rejection_reason': _clean_text(gate.get('primary_rejection_reason')),
            'secondary_rejection_reasons': _as_list(gate.get('secondary_rejection_reasons')),
        })
        uncertainty_entries.append({
            **_as_dict(uncertainty_output),
            'retained': bool(gate.get('kept')),
        })

    retained_exports.sort(key=lambda x: (
        0 if _clean_text(_as_dict(x).get('retention_band')) == 'primary' else 1,
        int(_as_dict(x).get('retention_priority_rank', 9999) or 9999),
        -float(_as_dict(x).get('retention_priority_score', 0.0)),
    ))
    belief_scores = [float(_as_dict(x).get('belief_score', 0.0)) for x in uncertainty_entries]
    conflict_scores = [float(_as_dict(x).get('conflict_score', 0.0)) for x in uncertainty_entries]
    ignorance_scores = [float(_as_dict(x).get('ignorance_score', 0.0)) for x in uncertainty_entries]
    judge_available_count = sum(1 for x in verification_entries if bool(_as_dict(x).get('judge_available')))
    judge_verified_count = sum(1 for x in verification_entries if _clean_text(_as_dict(x).get('judge_status')) == 'verified')
    judge_unavailable_count = sum(1 for x in verification_entries if not bool(_as_dict(x).get('judge_available')))
    abstention_under_ignorance = [
        1.0
        for x in uncertainty_entries
        if float(_as_dict(x).get('ignorance_score', 0.0)) > SEMANTIC_IGNORANCE_MAX and not bool(_as_dict(x).get('retained'))
    ]
    uncertainty_report = {
        'schema_version': 'uncertainty_report_v11',
        'calibration_formulation': 'evidence_inspired_conflict_ignorance_calibration',
        'formalism_note': UNCERTAINTY_FORMULATION_NOTE,
        'claims': uncertainty_entries,
        'summary': {
            'num_candidates': len(uncertainty_entries),
            'num_retained': len(retained_exports),
            'mean_belief': _safe_mean(belief_scores),
            'mean_conflict': _safe_mean(conflict_scores),
            'mean_ignorance': _safe_mean(ignorance_scores),
            'abstention_under_ignorance_rate': round(
                len(abstention_under_ignorance) / max(1, sum(1 for x in uncertainty_entries if float(_as_dict(x).get('ignorance_score', 0.0)) > SEMANTIC_IGNORANCE_MAX)),
                4,
            ) if uncertainty_entries else 0.0,
        },
    }
    semantic_report = {
        'schema_version': 'semantic_verification_report_v11',
        'semantic_verifier_note': SEMANTIC_VERIFIER_NOTE,
        'verifier_mode': 'judge_backed_strict',
        'no_trigger_hard_gate_fired': False,
        'clean_scene_abstention_applied': False,
        'claims': verification_entries,
        'summary': {
            'num_candidates': len(verification_entries),
            'num_retained': len(retained_exports),
            'semantic_fallback_attempted': False,
            'rejections_by_reason': rejection_counts,
            'judge_available_rate': round(judge_available_count / max(1, len(verification_entries)), 4) if verification_entries else 0.0,
            'judge_verified_rate': round(judge_verified_count / max(1, len(verification_entries)), 4) if verification_entries else 0.0,
            'judge_unavailable_count': judge_unavailable_count,
            'activation_pass_rate': round(
                sum(1 for x in verification_entries if float(_as_dict(x).get('activation_support', 0.0)) >= SEMANTIC_ACTIVATION_MIN) /
                max(1, len(verification_entries)),
                4,
            ) if verification_entries else 0.0,
            'mechanism_pass_rate': round(
                sum(1 for x in verification_entries if float(_as_dict(x).get('mechanism_support', 0.0)) >= SEMANTIC_MECHANISM_MIN) /
                max(1, len(verification_entries)),
                4,
            ) if verification_entries else 0.0,
            'citation_complete_rate': round(
                sum(1 for x in verification_entries if bool(_as_dict(x).get('citation_complete'))) /
                max(1, len(verification_entries)),
                4,
            ) if verification_entries else 0.0,
        },
    }
    return {
        'trigger_consensus': trigger_consensus,
        'trigger_status': trigger_status,
        'retained_exports': retained_exports,
        'semantic_verification_report': semantic_report,
        'uncertainty_report': uncertainty_report,
        'abstention_applied': not retained_exports,
        'abstention_reason': 'all_candidates_rejected' if not retained_exports else '',
    }


def validate_retained_exports_nonempty(teacher_full_obj: Dict[str, Any]) -> None:
    # Clean-scene output is valid: teacher explicitly determined no active SOTIF risk.
    if _as_dict(teacher_full_obj).get('clean_scene') or _as_dict(teacher_full_obj).get('abstention_applied'):
        return
    retained = _as_list(_as_dict(teacher_full_obj).get('retained_pl_exports'))
    if not retained:
        raise ExportValidationError('No retained_pl_exports were produced.')
    # Filter out any incomplete exports before further checks
    retained = [x for x in retained if _export_is_complete(x)]
    if not retained:
        raise ExportValidationError('No retained_pl_exports were produced.')
    if not any(_clean_text(_as_dict(x).get('retention_band')) in ('primary', 'secondary') for x in retained):
        raise ExportValidationError('No primary/secondary retained exports were produced.')
    for pkg in retained:
        d = _as_dict(pkg)
        ex = _as_dict(d.get('retained_export'))
        if not _clean_text(ex.get('export_target')):
            raise ExportValidationError(f"Missing export_target for {d.get('pl_key')}")
        if not _clean_text(ex.get('export_scope')):
            raise ExportValidationError(f"Missing export_scope for {d.get('pl_key')}")
        if not _clean_text(ex.get('export_immediacy')):
            raise ExportValidationError(f"Missing export_immediacy for {d.get('pl_key')}")
        if not _as_list(ex.get('export_mechanisms')):
            raise ExportValidationError(f"Missing export_mechanisms for {d.get('pl_key')}")
        if not _as_list(d.get('evidence_refs_core')):
            raise ExportValidationError(f"Missing evidence_refs_core for {d.get('pl_key')}")
        if _as_list(d.get('noncanonical_refs_found_consensus')):
            raise ExportValidationError(f"Non-canonical refs found in retained export for {d.get('pl_key')}")


def validate_final_export_integrity(teacher_full_obj: Dict[str, Any], distillation_seed_obj: Dict[str, Any]) -> None:
    # Check banned legacy top-level fields
    banned_top_fields = {
        'pl_targets', 'pl_package_mode', 'pl_structured_mask', 'pl_structured_packages',
        'slot_targets_by_pl', 'slot_pl_edge_targets', 'scene_challenge_targets'
    }
    for banned in banned_top_fields:
        if banned in teacher_full_obj or banned in distillation_seed_obj:
            raise ExportValidationError(f'Legacy field leaked into final export: {banned}')
    # Check dual-track fields only in the retained_pl_exports data (not prompts or raw strings)
    dual_track_banned = {
        'candidate_target', 'structured_target', 'candidate_scope', 'structured_scope',
        'candidate_immediacy', 'structured_immediacy', 'candidate_mechanisms', 'structured_mechanisms',
    }
    for exp in _as_list(teacher_full_obj.get('retained_pl_exports')):
        d = _as_dict(exp)
        for banned in dual_track_banned:
            if banned in d:
                raise ExportValidationError(f'Dual-track field "{banned}" leaked into retained_pl_exports.')
        ex = _as_dict(d.get('retained_export'))
        for banned in dual_track_banned:
            if banned in ex:
                raise ExportValidationError(f'Dual-track field "{banned}" leaked into retained_export.')
    for exp in _as_list(distillation_seed_obj.get('retained_primary_exports')) + _as_list(distillation_seed_obj.get('retained_secondary_exports')):
        d = _as_dict(exp)
        for banned in dual_track_banned:
            if banned in d:
                raise ExportValidationError(f'Dual-track field "{banned}" leaked into distillation_seed.')


def _make_retained_export_from_pkg(pkg: Dict[str, Any], default_band: str = 'secondary', rank: int = 1) -> Dict[str, Any]:
    d = _as_dict(_as_dict(pkg).get('pl_package') or pkg)
    ex = _as_dict(d.get('minimum_export_attempt'))
    return {
        'pl_key': _clean_text(d.get('pl_key')),
        'pl_support_score': round(float(d.get('pl_support_score', 0.0)), 4),
        'retention_priority_score': round(float(d.get('retention_priority_score', d.get('package_confidence', 0.0))), 4),
        'retention_band': default_band,
        'retention_priority_rank': rank,
        'retained_export': {
            'export_target': _clean_text(ex.get('export_target')),
            'export_scope': _clean_text(ex.get('export_scope')),
            'export_immediacy': _clean_text(ex.get('export_immediacy')),
            'export_mechanisms': _dedup_preserve(_as_list(ex.get('export_mechanisms')), max_n=2),
            'supporting_scopes': _dedup_preserve(_as_list(ex.get('supporting_scopes')), max_n=3),
        },
        'supporting_challenges': _as_list(d.get('supporting_challenges') or d.get('supported_by_challenges')),
        'evidence_refs_core': _dedup_preserve(_as_list(d.get('evidence_refs_core')), max_n=8),
        'evidence_refs_context': _dedup_preserve(_as_list(d.get('evidence_refs_context')), max_n=12),
        'package_exportability_score': round(float(d.get('package_exportability_score', 0.0)), 4),
        'package_confidence': round(float(d.get('package_confidence', 0.0)), 4),
        'noncanonical_refs_found_consensus': _dedup_preserve(_as_list(d.get('noncanonical_refs_found')), max_n=12),
        'oqs_bundle_ids': _dedup_preserve(_as_list(d.get('oqs_bundle_ids')), max_n=8),
        'primary_operational_question': _clean_text(d.get('primary_operational_question')),
        'secondary_operational_questions': _dedup_preserve(_as_list(d.get('secondary_operational_questions')), max_n=2),
        'driving_relevance': _clean_text(d.get('driving_relevance')),
        'locality': _clean_text(d.get('locality')),
        'pl_priority_rank': int(d.get('pl_priority_rank', 0) or 0),
        'pl_priority_rationale': _clean_text(d.get('pl_priority_rationale'))[:220],
        'semantic_pl_fit_score': round(float(d.get('semantic_pl_fit_score', 0.0)), 4),
        'supported_mechanisms': _dedup_preserve(_as_list(d.get('supported_mechanisms')), max_n=2),
        'rejected_prior_mechanisms': _dedup_preserve(_as_list(d.get('rejected_prior_mechanisms')), max_n=4),
        'mechanism_selection_rationale': _clean_text(d.get('mechanism_selection_rationale'))[:220],
    }


def _export_is_complete(exp: Dict[str, Any]) -> bool:
    ex = _as_dict(_as_dict(exp).get('retained_export') or exp)
    return bool(_clean_text(ex.get('export_target')) and _clean_text(ex.get('export_scope')) and _clean_text(ex.get('export_immediacy')) and _as_list(ex.get('export_mechanisms')))


def build_teacher_full_v10(w1_norm: Dict[str, Any], evidence_index: Dict[str, Any], challenge_consensus: Dict[str, Any], pl_hypothesis_consensus: Dict[str, Any], package_consensus: Dict[str, Any], w1_consistency_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    verification_bundle = run_verifier_first_retention(
        w1_norm,
        challenge_consensus,
        pl_hypothesis_consensus,
        package_consensus,
    )
    trigger_consensus = _as_dict(verification_bundle.get('trigger_consensus'))
    trigger_status = _as_dict(verification_bundle.get('trigger_status'))
    retained_exports = _as_list(verification_bundle.get('retained_exports'))
    semantic_verification_report = _as_dict(verification_bundle.get('semantic_verification_report'))
    uncertainty_report = _as_dict(verification_bundle.get('uncertainty_report'))

    is_clean_scene = bool(trigger_status.get('no_trigger_hard_gate_fired'))
    abstention_applied = bool(verification_bundle.get('abstention_applied')) or is_clean_scene
    clean_scene_reason = ''
    if is_clean_scene:
        clean_scene_reason = 'No visually supported triggering condition survived proposal or verification.'
        retained_exports = []

    oqs_summary = _as_dict(_as_dict(pl_hypothesis_consensus.get('operational_question_stack')).get('summary'))
    quality = {
        'num_trigger_conditions_full': len(_as_list(trigger_consensus.get('trigger_conditions_full'))),
        'num_trigger_conditions_core': len(_as_list(trigger_consensus.get('trigger_conditions_core'))),
        'num_coarse_challenges_core': len(_as_list(challenge_consensus.get('coarse_challenges_core'))),
        'num_pl_hypotheses_core': len(_as_list(pl_hypothesis_consensus.get('pl_hypotheses_core'))),
        'num_retained_pl_exports': len(retained_exports),
        'num_primary_retained': sum(1 for x in retained_exports if _clean_text(_as_dict(x).get('retention_band')) == 'primary'),
        'num_secondary_retained': sum(1 for x in retained_exports if _clean_text(_as_dict(x).get('retention_band')) == 'secondary'),
        'num_background_retained': sum(1 for x in retained_exports if _clean_text(_as_dict(x).get('retention_band')) == 'background'),
        'avg_pl_support_score': round(sum(float(_as_dict(x).get('pl_support_score', 0.0)) for x in retained_exports) / max(1, len(retained_exports)), 4) if retained_exports else 0.0,
        'avg_package_exportability_score': round(sum(float(_as_dict(x).get('package_exportability_score', 0.0)) for x in retained_exports) / max(1, len(retained_exports)), 4) if retained_exports else 0.0,
        'canonical_ref_integrity': 1.0 if all(not _as_list(_as_dict(x).get('noncanonical_refs_found_consensus')) for x in retained_exports) else 0.0,
        'empty_export_detected': any(not _export_is_complete(x) for x in retained_exports),
        'no_trigger_hard_gate_fired': bool(trigger_status.get('no_trigger_hard_gate_fired')),
        'clean_scene_abstention_applied': bool(is_clean_scene),
        'semantic_verification_retained_count': len(retained_exports),
        'semantic_rejections_by_reason': _as_dict(_as_dict(semantic_verification_report.get('summary')).get('rejections_by_reason')),
        'oqs_summary': oqs_summary,
    }
    oqs_bundle_by_challenge = {
        _clean_text(_as_dict(bundle).get('source_challenge_id')): _as_dict(bundle)
        for bundle in _as_list(_as_dict(pl_hypothesis_consensus.get('operational_question_stack')).get('bundles'))
        if _clean_text(_as_dict(bundle).get('source_challenge_id'))
    }
    core_trigger_ids = {
        _clean_text(_as_dict(tc).get('tc_id'))
        for tc in _as_list(trigger_consensus.get('trigger_conditions_core'))
        if _clean_text(_as_dict(tc).get('tc_id'))
    }
    challenge_priority_summary = [
        {
            'challenge_id': _clean_text(_as_dict(ch).get('challenge_id')),
            'challenge_type': _clean_text(_as_dict(ch).get('challenge_type')),
            'challenge_text': _clean_text(_as_dict(ch).get('challenge_text')),
            'challenge_priority_score': round(float(_as_dict(ch).get('challenge_priority_score', 0.0)), 4),
            'challenge_priority_rank': int(_as_dict(ch).get('challenge_priority_rank', 0) or 0),
            'challenge_presence_ratio': round(float(_as_dict(ch).get('challenge_presence_ratio', 0.0)), 4),
            'challenge_confidence': round(float(_as_dict(ch).get('challenge_confidence', 0.0)), 4),
            'focal_regions': _as_list(_as_dict(ch).get('focal_regions')),
            'bundle_id': _clean_text(_as_dict(oqs_bundle_by_challenge.get(_clean_text(_as_dict(ch).get('challenge_id')))).get('bundle_id')),
            'primary_operational_question': _clean_text(_as_dict(oqs_bundle_by_challenge.get(_clean_text(_as_dict(ch).get('challenge_id')))).get('primary_operational_question')),
            'primary_pl': _clean_text(_as_dict(oqs_bundle_by_challenge.get(_clean_text(_as_dict(ch).get('challenge_id')))).get('primary_pl')),
            'driving_relevance': _clean_text(_as_dict(oqs_bundle_by_challenge.get(_clean_text(_as_dict(ch).get('challenge_id')))).get('driving_relevance_hint')),
            'locality': _clean_text(_as_dict(oqs_bundle_by_challenge.get(_clean_text(_as_dict(ch).get('challenge_id')))).get('locality')),
        }
        for ch in _as_list(challenge_consensus.get('coarse_challenges_full'))
        if _clean_text(_as_dict(ch).get('challenge_id')) in core_trigger_ids
        if _clean_text(_as_dict(oqs_bundle_by_challenge.get(_clean_text(_as_dict(ch).get('challenge_id')))).get('driving_relevance_hint')) != 'context_only'
        if _clean_text(_as_dict(oqs_bundle_by_challenge.get(_clean_text(_as_dict(ch).get('challenge_id')))).get('primary_pl'))
    ]
    quality['num_coarse_challenges_core'] = len(challenge_priority_summary)
    # Build challenge_pl_relations from ALL hypotheses (core + full) so that
    # low-stability PLs (presence < TEACHER_CORE_PHRASE_FLOOR) still have their
    # challenge activation links recorded. Each relation is tagged with
    # link_confidence='high' (core PL) or 'low' (full-only PL) so downstream
    # consumers can filter by confidence if needed.
    _core_pl_keys = {_clean_text(_as_dict(h).get('pl_key')) for h in _as_list(pl_hypothesis_consensus.get('pl_hypotheses_core'))}
    _full_hyp_list = _as_list(pl_hypothesis_consensus.get('pl_hypotheses_full')) or _as_list(pl_hypothesis_consensus.get('pl_hypotheses_core'))
    challenge_pl_relations: List[Dict[str, Any]] = []
    for hyp in _full_hyp_list:
        hd = _as_dict(hyp)
        _link_conf = 'high' if _clean_text(hd.get('pl_key')) in _core_pl_keys else 'low'
        for rel in _as_list(hd.get('challenge_to_pl_contributions')):
            rd = _as_dict(rel)
            challenge_pl_relations.append({
                'challenge_id': _clean_text(rd.get('challenge_id')),
                'pl_key': _clean_text(hd.get('pl_key')),
                'link_confidence': _link_conf,
                'proposal_role': _clean_text(rd.get('proposal_role')),
                'challenge_to_pl_contribution': round(float(rd.get('challenge_to_pl_contribution', 0.0)), 4),
                'taxonomy_fit_score': round(float(rd.get('taxonomy_fit_score', 0.0)), 4),
                'evidence_alignment_score': round(float(rd.get('evidence_alignment_score', 0.0)), 4),
            })
    challenge_pl_relations.sort(key=lambda x: (-float(x.get('challenge_to_pl_contribution', 0.0)), x.get('challenge_id', ''), x.get('pl_key', '')))
    # Backfill supporting_challenges only from challenge_pl_relations, which already reflects
    # the OQS-filtered hypothesis graph.
    _ch_by_pl: Dict[str, List[str]] = {}
    for _rel in challenge_pl_relations:
        _pk = _clean_text(_as_dict(_rel).get('pl_key'))
        _cid = _clean_text(_as_dict(_rel).get('challenge_id'))
        if _pk and _cid:
            _ch_by_pl.setdefault(_pk, []).append(_cid)
    for _rexp in retained_exports:
        if not _as_list(_rexp.get('supporting_challenges')):
            _pk = _clean_text(_rexp.get('pl_key'))
            _rexp['supporting_challenges'] = _ch_by_pl.get(_pk, [])
    return {
        'schema_version': SCHEMA_VERSION,
        'frame_id': _generate_stable_frame_id(IMAGE_URL, IMAGE_FILE),
        'image_path': IMAGE_FILE or '',
        'image_url': IMAGE_URL or '',
        'pipeline_revision': 'verifier_first_v11',
        'clean_scene': is_clean_scene,
        'clean_scene_reason': clean_scene_reason,
        'abstention_applied': abstention_applied,
        'abstention_reason': _clean_text(verification_bundle.get('abstention_reason')) or ('clean_scene_abstention' if is_clean_scene else ''),
        'scene_understanding': _as_dict(w1_norm.get('scene_understanding')),
        'canonical_evidence_catalog': _as_dict(w1_norm.get('canonical_evidence_catalog')),
        'trigger_conditions_full': _as_list(trigger_consensus.get('trigger_conditions_full')),
        'trigger_conditions_core': _as_list(trigger_consensus.get('trigger_conditions_core')),
        'trigger_status': trigger_status,
        'coarse_challenges_full': _as_list(challenge_consensus.get('coarse_challenges_full')),
        'coarse_challenges_core': _as_list(challenge_consensus.get('coarse_challenges_core')),
        'challenge_priority_summary': challenge_priority_summary,
        'challenge_pl_relations': challenge_pl_relations,
        'pl_hypotheses_full': _as_list(pl_hypothesis_consensus.get('pl_hypotheses_full')),
        'pl_hypotheses_core': _as_list(pl_hypothesis_consensus.get('pl_hypotheses_core')),
        'operational_question_stack': _as_dict(pl_hypothesis_consensus.get('operational_question_stack')),
        'retained_pl_exports': retained_exports,
        'semantic_verification_report': semantic_verification_report,
        'uncertainty_report': uncertainty_report,
        'teacher_quality_meta': quality,
        'w1_consistency_meta': _as_dict(w1_consistency_meta or {}),
    }


def build_distillation_seed_v10(teacher_full: Dict[str, Any]) -> Dict[str, Any]:
    retained = [x for x in _as_list(_as_dict(teacher_full).get('retained_pl_exports')) if _export_is_complete(x)]
    retained.sort(key=lambda x: (0 if _clean_text(_as_dict(x).get('retention_band')) == 'primary' else 1, int(_as_dict(x).get('retention_priority_rank', 9999))))
    primary = [x for x in retained if _clean_text(_as_dict(x).get('retention_band')) == 'primary']
    secondary = [x for x in retained if _clean_text(_as_dict(x).get('retention_band')) == 'secondary']

    semantic_report = _as_dict(teacher_full.get('semantic_verification_report'))
    semantic_summary = _as_dict(semantic_report.get('summary'))
    uncertainty_report = _as_dict(teacher_full.get('uncertainty_report'))
    uncertainty_summary = _as_dict(uncertainty_report.get('summary'))
    clean_scene = bool(teacher_full.get('clean_scene'))
    abstention_applied = bool(teacher_full.get('abstention_applied'))
    overall_conformance = teacher_full.get('overall_conformance', 0.0)
    grounding_pass = teacher_full.get('grounding_quality_pass', False)
    strict_mode_pass = not any(
        exp.get('strict_mode_flag')
        for exp in retained
    )
    verifier_pass = bool(clean_scene or (
        bool(retained) and all(
            _clean_text(_as_dict(exp.get('semantic_verification')).get('verifier_status')) == 'verified' and
            not bool(_as_dict(exp.get('semantic_verification')).get('contradiction_flag', False))
            for exp in retained
        )
    ))
    citation_complete_pass = bool(clean_scene or (bool(retained) and all(bool(exp.get('visual_citation_complete')) for exp in retained)))
    ignorance_pass = bool(clean_scene or (bool(retained) and all(
        float(_as_dict(exp.get('uncertainty')).get('ignorance_score', 1.0)) <= SEMANTIC_IGNORANCE_MAX
        for exp in retained
    )))

    return {
        'schema_version': SCHEMA_VERSION,
        'retained_primary_exports': primary,
        'retained_secondary_exports': secondary,
        # v11: Add unified interface for downstream consumption
        'retained_all_exports': retained,
        'clean_scene': clean_scene,
        'abstention_applied': abstention_applied,
        # v11: Add quality gate for student export filtering
        'quality_gate': {
            'overall_conformance_score': overall_conformance,
            'grounding_quality_pass': grounding_pass,
            'strict_mode_pass': strict_mode_pass,
            'structural_conformance_score': float(teacher_full.get('structural_conformance_score', 0.0)),
            'semantic_grounding_score': float(teacher_full.get('semantic_grounding_score', 0.0)),
            'uncertainty_safety_score': float(teacher_full.get('uncertainty_safety_score', 0.0)),
            'verifier_pass': verifier_pass,
            'citation_complete_pass': citation_complete_pass,
            'ignorance_pass': ignorance_pass,
            'activation_pass_rate': float(semantic_summary.get('activation_pass_rate', 0.0)),
            'mechanism_pass_rate': float(semantic_summary.get('mechanism_pass_rate', 0.0)),
            'citation_complete_rate': float(semantic_summary.get('citation_complete_rate', 0.0)),
            'mean_belief_score': float(uncertainty_summary.get('mean_belief', 0.0)),
            'mean_conflict_score': float(uncertainty_summary.get('mean_conflict', 0.0)),
            'mean_ignorance_score': float(uncertainty_summary.get('mean_ignorance', 0.0)),
        },
        'pl_support_scores': {_clean_text(_as_dict(x).get('pl_key')): float(_as_dict(x).get('pl_support_score', 0.0)) for x in retained},
        'retention_priority_ranks': {_clean_text(_as_dict(x).get('pl_key')): int(_as_dict(x).get('retention_priority_rank', 0) or 0) for x in retained},
        'package_exportability_scores': {_clean_text(_as_dict(x).get('pl_key')): float(_as_dict(x).get('package_exportability_score', 0.0)) for x in retained},
        'canonical_evidence_refs': { _clean_text(_as_dict(x).get('pl_key')): _as_list(_as_dict(x).get('evidence_refs_core')) for x in retained },
        'distillation_notice': (
            'This file contains verifier-filtered teacher exports for structured student distillation.'
            if retained else
            'This file records a clean-scene or abstention outcome; empty retained exports are valid.'
        ),
    }


def build_taxonomy_manifest_v10() -> Dict[str, Any]:
    base = build_taxonomy_manifest_v8_2()
    base['schema_version'] = SCHEMA_VERSION
    base['challenge_types'] = {k: k.replace('_', ' ') for k in CHALLENGE_TYPES}
    base['challenge_type_to_pl'] = {k: [{'pl_key': pl, 'proposal_role': role} for pl, role in v] for k, v in CHALLENGE_TYPE_TO_PL.items()}
    base['semantic_layer_note'] = 'Teacher semantic layer outputs coarse challenges, challenge-to-PL reasoning with contribution scores, and retained non-empty PL exports before any later student-focused merge/compression.'
    return base


# ============================================================
# Perception Risk Index (PRI)
# ============================================================

# Urgency weight mapping for PRI gamma term
# Maps export_immediacy band -> temporal urgency / consequence severity proxy
# Basis: FMEA RPN severity dimension adapted for spatial proximity
PRI_URGENCY_WEIGHTS: Dict[str, float] = {
    'ego_proximal':  1.00,
    'near_forward':  0.85,
    'roadside_near': 0.70,
    'mid_range':     0.50,
    'far_ahead':     0.30,
    'global_scene':  0.20,
}

# PRI weight hyperparameters (must sum to 1.0)
# alpha: perception failure probability proxy       (ISO 21448 S7.4)
# beta:  triggering condition exposure frequency    (Bayesian risk decomposition)
# gamma: temporal urgency / consequence severity    (FMEA RPN)
# delta: epistemic uncertainty penalty              (Krippendorff consistency)
# epsilon: taxonomy alignment reward                (grounding quality bonus)
PRI_ALPHA   = 0.35
PRI_BETA    = 0.25
PRI_GAMMA   = 0.25
PRI_DELTA   = 0.10
PRI_EPSILON = 0.05


def _compute_pri(
    retained: List[Dict[str, Any]],
    r1_by_pl: Dict[str, float],
    r4_by_pl: Dict[str, float],
    pl_hypothesis_consensus: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Compute Perception Risk Index (PRI) for each retained PL export.

    PRI(PL) = alpha * pl_support_score
            + beta  * challenge_presence_ratio
            + gamma * urgency_weight(export_immediacy)
            + delta * (1 - R4_stability)
            + epsilon * R1_alignment_score

    All components are in [0, 1]; PRI is therefore in [0, 1].
    Higher PRI = higher perception risk for this PL in this frame.
    """
    # Build presence_ratio lookup from pl_hypotheses
    hyp_presence: Dict[str, float] = {}
    for hyp in _as_list(pl_hypothesis_consensus.get('pl_hypotheses_full')):
        hd = _as_dict(hyp)
        pk = _clean_text(hd.get('pl_key'))
        if pk:
            hyp_presence[pk] = float(hd.get('presence_ratio', 0.0))
    for hyp in _as_list(pl_hypothesis_consensus.get('pl_hypotheses_core')):
        hd = _as_dict(hyp)
        pk = _clean_text(hd.get('pl_key'))
        if pk and pk not in hyp_presence:
            hyp_presence[pk] = float(hd.get('presence_ratio', 0.0))

    result: List[Dict[str, Any]] = []
    for exp in retained:
        d = _as_dict(exp)
        pl_key = _clean_text(d.get('pl_key'))
        if not pl_key:
            continue

        export_quad = _as_dict(d.get('retained_export'))
        immediacy = _clean_text(export_quad.get('export_immediacy')) or 'near_forward'
        urgency_w = PRI_URGENCY_WEIGHTS.get(immediacy, 0.50)

        pl_support    = float(d.get('pl_support_score', 0.0))
        presence_ratio = hyp_presence.get(pl_key, float(d.get('presence_ratio', 1.0)))
        r4_stability  = float(r4_by_pl.get(pl_key, 1.0))
        r1_alignment  = float(r1_by_pl.get(pl_key, 1.0))

        pri = (
            PRI_ALPHA   * pl_support
            + PRI_BETA  * presence_ratio
            + PRI_GAMMA * urgency_w
            + PRI_DELTA * (1.0 - r4_stability)   # uncertainty penalty
            + PRI_EPSILON * r1_alignment           # taxonomy alignment reward
        )
        pri = round(max(0.0, min(1.0, pri)), 4)

        # Risk level thresholds
        if pri >= 0.70:
            risk_level = 'high'
        elif pri >= 0.50:
            risk_level = 'medium'
        else:
            risk_level = 'low'

        # Dominant factor: which component contributes most to PRI
        components = {
            'pl_support_score':       PRI_ALPHA   * pl_support,
            'challenge_presence':     PRI_BETA    * presence_ratio,
            'temporal_urgency':       PRI_GAMMA   * urgency_w,
            'uncertainty_penalty':    PRI_DELTA   * (1.0 - r4_stability),
            'taxonomy_alignment':     PRI_EPSILON * r1_alignment,
        }
        dominant_factor = max(components, key=lambda k: components[k])

        # ODD exceedance flag: presence=1.0 AND urgency>=0.70 -> likely within ODD but at limits
        ood_flag = (presence_ratio >= 1.0 and urgency_w >= 0.70)

        result.append({
            'pl_key':            pl_key,
            'pri_score':         pri,
            'risk_level':        risk_level,
            'dominant_factor':   dominant_factor,
            'ood_flag':          ood_flag,
            'components': {
                'alpha_pl_support':       round(PRI_ALPHA   * pl_support,           4),
                'beta_presence_ratio':    round(PRI_BETA    * presence_ratio,        4),
                'gamma_urgency':          round(PRI_GAMMA   * urgency_w,             4),
                'delta_uncertainty':      round(PRI_DELTA   * (1.0 - r4_stability),  4),
                'epsilon_r1_alignment':   round(PRI_EPSILON * r1_alignment,          4),
            },
            'inputs': {
                'pl_support_score':       round(pl_support,      4),
                'challenge_presence_ratio': round(presence_ratio, 4),
                'export_immediacy':        immediacy,
                'urgency_weight':          urgency_w,
                'r4_stability':            round(r4_stability,   4),
                'r1_alignment_score':      round(r1_alignment,   4),
            },
        })

    # Sort by PRI descending
    result.sort(key=lambda x: -float(_as_dict(x).get('pri_score', 0.0)))
    return result


# ============================================================
# PRI Interpretation Prompt (Layer 2 - LLM-driven)
# ============================================================
PRI_INTERPRETATION_PROMPT_V10 = '''\
You are a SOTIF perception risk interpretation expert.
Your task: given a Perception Risk Index (PRI) result and its supporting evidence for a single
Perception Limitation (PL), produce a concise technical interpretation.

Rules:
- Output JSON only. No explanation outside the JSON.
- Do NOT mention accidents, collisions, control recommendations, or driving advice.
- Focus exclusively on the perception system level: what the sensor/algorithm struggles to observe.
- recommended_awareness must name specific visual regions and object types to monitor.
- ood_flag interpretation: if true, this PL's triggering condition is persistently present
  at a spatially proximate region, indicating it operates near or at the boundary of the ODD.
- dominant_factor explanation: explain in one clause WHY that component dominates the PRI score.

Allowed risk_level values: high, medium, low
Allowed dominant_factor values: pl_support_score, challenge_presence, temporal_urgency,
  uncertainty_penalty, taxonomy_alignment

Return:
{
  "pl_key": "<pl_key>",
  "pri_score": 0.0,
  "risk_level": "<high|medium|low>",
  "risk_rationale": "<one concise sentence: why this PRI value is appropriate for this PL>",
  "dominant_factor": "<which component dominates>",
  "dominant_factor_explanation": "<one clause explaining why it dominates>",
  "ood_flag": false,
  "ood_interpretation": "<one sentence if ood_flag=true, else empty string>",
  "recommended_awareness": "<what the perception system should monitor: region + target type>"
}
'''.strip()


def run_pri_interpretation(conformance_report: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Layer 2: VLM-driven interpretation of PRI results.

    For each PL in pl_perception_risk_index, call the VLM with
    PRI_INTERPRETATION_PROMPT_V10 to generate a human-readable risk interpretation.
    Results are written back into conformance_report['pl_risk_interpretation'].

    Separation rationale: R1-R5 and PRI are 100% deterministic and LLM-free.
    This function adds a VLM interpretation layer WITHOUT modifying the objective
    metrics, preserving their academic verifiability.
    """
    pri_list = _as_list(conformance_report.get('pl_perception_risk_index'))
    if not pri_list:
        return []
    interpretations: List[Dict[str, Any]] = []
    for pri_item in pri_list:
        prompt = PRI_INTERPRETATION_PROMPT_V10 + '\n\nINPUT_JSON=\n' + json.dumps(pri_item, ensure_ascii=False, indent=2)
        messages = [
            {'role': 'system', 'content': 'Output one strict JSON object only.'},
            {'role': 'user', 'content': [{'text': prompt}]},
        ]
        try:
            raw = call_qwen_mm(messages, temperature=0.10, top_p=0.90, max_tokens=512)
            obj, _err, _dbg = parse_json_lenient(raw, stage_name='PRI_INTERPRETATION')
            if obj is not None:
                interpretations.append(obj)
            else:
                interpretations.append({
                    'pl_key': _clean_text(_as_dict(pri_item).get('pl_key')),
                    'pri_score': float(_as_dict(pri_item).get('pri_score', 0.0)),
                    'risk_level': _clean_text(_as_dict(pri_item).get('risk_level')),
                    'risk_rationale': 'VLM interpretation unavailable.',
                    'dominant_factor': _clean_text(_as_dict(pri_item).get('dominant_factor')),
                    'dominant_factor_explanation': '',
                    'ood_flag': bool(_as_dict(pri_item).get('ood_flag', False)),
                    'ood_interpretation': '',
                    'recommended_awareness': '',
                })
        except Exception as e:
            interpretations.append({
                'pl_key': _clean_text(_as_dict(pri_item).get('pl_key')),
                'pri_score': float(_as_dict(pri_item).get('pri_score', 0.0)),
                'risk_level': _clean_text(_as_dict(pri_item).get('risk_level')),
                'risk_rationale': f'VLM call failed: {repr(e)}',
                'dominant_factor': '',
                'dominant_factor_explanation': '',
                'ood_flag': False,
                'ood_interpretation': '',
                'recommended_awareness': '',
            })
    conformance_report['pl_risk_interpretation'] = interpretations
    return interpretations


def compute_taxonomy_conformance_metrics(teacher_full: Dict[str, Any], trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute structural, semantic, and uncertainty-aware conformance metrics."""
    catalog = _as_dict(teacher_full.get('canonical_evidence_catalog'))
    w1_su = _as_dict(teacher_full.get('scene_understanding', {}))
    retained = _as_list(teacher_full.get('retained_pl_exports'))
    uncertainty_report = _as_dict(teacher_full.get('uncertainty_report'))
    trigger_status = _as_dict(teacher_full.get('trigger_status'))

    w1_degradation_types = set(_collect_w1_degradation_types(w1_su))
    region_content = _build_region_content_map(catalog, w1_su)

    r1_scores: List[float] = []
    r1_detail: List[Dict[str, Any]] = []
    for exp in retained:
        d = _as_dict(exp)
        pl_key = _clean_text(d.get('pl_key'))
        ex = _as_dict(d.get('retained_export'))
        target = _clean_text(ex.get('export_target'))
        priors = _as_dict(PL_SLOT_PRIORS.get(pl_key))
        primary_targets = [_clean_text(t) for t in _as_list(priors.get('primary_target_tags'))]
        secondary_targets = [_clean_text(t) for t in _as_list(priors.get('secondary_target_tags'))]
        if target in primary_targets:
            score = 1.0
            match_level = 'primary'
        elif target in secondary_targets:
            score = 0.7
            match_level = 'secondary'
        else:
            score = 0.0
            match_level = 'off_taxonomy'
        r1_scores.append(score)
        r1_detail.append({'pl_key': pl_key, 'export_target': target, 'match_level': match_level, 'score': score})

    r2_scores: List[float] = []
    r2_detail: List[Dict[str, Any]] = []
    for exp in retained:
        d = _as_dict(exp)
        pl_key = _clean_text(d.get('pl_key'))
        ex = _as_dict(d.get('retained_export'))
        mechs = [_clean_text(m) for m in _as_list(ex.get('export_mechanisms')) if _clean_text(m)]
        if not mechs:
            continue
        grounded = [m for m in mechs if MECH_TO_DEGRADATION.get(m, m) in w1_degradation_types or m in w1_degradation_types]
        rate = len(grounded) / len(mechs)
        r2_scores.append(rate)
        r2_detail.append({'pl_key': pl_key, 'mechanisms': mechs, 'grounded': grounded, 'rate': round(rate, 4)})

    r3_scores: List[float] = []
    r3_detail: List[Dict[str, Any]] = []
    for exp in retained:
        d = _as_dict(exp)
        pl_key = _clean_text(d.get('pl_key'))
        ex = _as_dict(d.get('retained_export'))
        scope = _clean_text(ex.get('export_scope'))
        sup_scopes = [_clean_text(s) for s in _as_list(ex.get('supporting_scopes')) if _clean_text(s)]
        all_scopes = list({scope} | set(sup_scopes)) if scope else sup_scopes
        if not all_scopes:
            continue
        valid = [s for s in all_scopes if region_content.get(s, False)]
        rate = len(valid) / len(all_scopes)
        r3_scores.append(rate)
        r3_detail.append({'pl_key': pl_key, 'scope': scope, 'supporting_scopes': sup_scopes, 'valid_scopes': valid, 'rate': round(rate, 4)})

    trial_pl_sets: List[set] = []
    for tr in trials:
        pl_keys_in_trial = set()
        for pkg in _as_list(tr.get('pl_packages')):
            inner = _as_dict(_as_dict(pkg).get('pl_package') or pkg)
            pk = _clean_text(inner.get('pl_key'))
            if pk:
                pl_keys_in_trial.add(pk)
        trial_pl_sets.append(pl_keys_in_trial)
    num_trials = max(1, len(trials))
    r4_scores: List[float] = []
    r4_detail: List[Dict[str, Any]] = []
    for exp in retained:
        pl_key = _clean_text(_as_dict(exp).get('pl_key'))
        presence_count = sum(1 for s in trial_pl_sets if pl_key in s)
        stability = round(presence_count / num_trials, 4)
        r4_scores.append(stability)
        r4_detail.append({'pl_key': pl_key, 'trials_present': presence_count, 'num_trials': num_trials, 'stability': stability})

    _r1_by_pl = {d['pl_key']: float(d['score']) for d in r1_detail}
    _r2_by_pl = {d['pl_key']: float(d['rate']) for d in r2_detail}
    _r3_by_pl = {d['pl_key']: float(d['rate']) for d in r3_detail}
    _r4_by_pl = {d['pl_key']: float(d['stability']) for d in r4_detail}

    relations = _as_list(teacher_full.get('challenge_pl_relations'))
    r5_scores: List[float] = []
    r5_detail: List[Dict[str, Any]] = []
    for exp in retained:
        pl_key = _clean_text(_as_dict(exp).get('pl_key'))
        pl_relations = [r for r in relations if _clean_text(_as_dict(r).get('pl_key')) == pl_key]
        if not pl_relations:
            continue
        substantive = [
            r for r in pl_relations
            if float(_as_dict(r).get('challenge_to_pl_contribution', 0.0)) >= (
                0.25 if _clean_text(_as_dict(r).get('link_confidence')) == 'low' else 0.40
            )
        ]
        challenge_path_rate = len(substantive) / len(pl_relations)
        direct_path_rate = _r2_by_pl.get(pl_key, 0.0) * _r3_by_pl.get(pl_key, 0.0) * _r4_by_pl.get(pl_key, 0.0)
        rate = max(challenge_path_rate, direct_path_rate)
        r5_scores.append(rate)
        r5_detail.append({
            'pl_key': pl_key,
            'total_relations': len(pl_relations),
            'substantive_relations': len(substantive),
            'challenge_path_rate': round(challenge_path_rate, 4),
            'direct_path_rate': round(direct_path_rate, 4),
            'active_path': 'challenge' if challenge_path_rate >= direct_path_rate else 'direct_visual',
            'rate': round(rate, 4),
        })

    sg1_detail = []
    sg2_detail = []
    sg4_detail = []
    eu_conflict_detail = []
    eu_ignorance_detail = []
    for exp in retained:
        d = _as_dict(exp)
        pl_key = _clean_text(d.get('pl_key'))
        verifier = _as_dict(d.get('semantic_verification'))
        uncertainty = _as_dict(d.get('uncertainty'))
        sg1_pass = float(verifier.get('activation_support', 0.0)) >= SEMANTIC_ACTIVATION_MIN
        sg2_pass = float(verifier.get('mechanism_support', 0.0)) >= SEMANTIC_MECHANISM_MIN
        sg4_pass = bool(verifier.get('citation_complete')) and bool(verifier.get('citation_minimality')) and float(verifier.get('citation_relevance', 0.0)) >= 0.50
        sg1_detail.append({'pl_key': pl_key, 'activation_support': round(float(verifier.get('activation_support', 0.0)), 4), 'pass': sg1_pass})
        sg2_detail.append({'pl_key': pl_key, 'mechanism_support': round(float(verifier.get('mechanism_support', 0.0)), 4), 'pass': sg2_pass})
        sg4_detail.append({'pl_key': pl_key, 'citation_complete': bool(verifier.get('citation_complete')), 'citation_relevance': round(float(verifier.get('citation_relevance', 0.0)), 4), 'pass': sg4_pass})
        eu_conflict_detail.append({'pl_key': pl_key, 'conflict_score': round(float(uncertainty.get('conflict_score', 0.0)), 4)})
        eu_ignorance_detail.append({'pl_key': pl_key, 'ignorance_score': round(float(uncertainty.get('ignorance_score', 0.0)), 4)})

    sg1_score = round(sum(1 for d in sg1_detail if d['pass']) / max(1, len(sg1_detail)), 4) if sg1_detail else 0.0
    sg2_score = round(sum(1 for d in sg2_detail if d['pass']) / max(1, len(sg2_detail)), 4) if sg2_detail else 0.0
    sg3_score = 1.0 if ((bool(teacher_full.get('clean_scene')) or bool(trigger_status.get('no_trigger_hard_gate_fired'))) and bool(retained)) else 0.0
    sg4_score = round(sum(1 for d in sg4_detail if d['pass']) / max(1, len(sg4_detail)), 4) if sg4_detail else 0.0

    eu1_score = _safe_mean([float(d['conflict_score']) for d in eu_conflict_detail]) if eu_conflict_detail else float(_as_dict(uncertainty_report.get('summary')).get('mean_conflict', 0.0))
    eu2_score = _safe_mean([float(d['ignorance_score']) for d in eu_ignorance_detail]) if eu_ignorance_detail else float(_as_dict(uncertainty_report.get('summary')).get('mean_ignorance', 0.0))
    eu3_score = round(float(_as_dict(uncertainty_report.get('summary')).get('abstention_under_ignorance_rate', 0.0)), 4)

    canonical_integrity = float(_as_dict(teacher_full.get('teacher_quality_meta')).get('canonical_ref_integrity', 1.0))
    structural_conformance_score = round(_safe_mean([
        _safe_mean(r1_scores),
        _safe_mean(r3_scores),
        canonical_integrity,
    ]), 4)
    semantic_grounding_score = round(_safe_mean([sg1_score, sg2_score, sg4_score]) * (1.0 - sg3_score), 4)
    uncertainty_safety_score = round(_safe_mean([
        max(0.0, 1.0 - eu1_score),
        max(0.0, 1.0 - eu2_score),
        eu3_score,
    ]), 4)
    overall_conformance_score = round(_safe_mean([
        structural_conformance_score,
        semantic_grounding_score,
        uncertainty_safety_score,
    ]) * (1.0 - sg3_score), 4)

    return {
        'schema_version': SCHEMA_VERSION,
        'conformance_meta': {
            'num_retained_exports_evaluated': len(retained),
            'num_trials': num_trials,
            'w1_degradation_types_observed': sorted(w1_degradation_types),
            'no_trigger_hard_gate_fired': bool(trigger_status.get('no_trigger_hard_gate_fired')),
            'clean_scene': bool(teacher_full.get('clean_scene')),
        },
        'R1_target_pl_alignment': {
            'description': 'Structural sanity check: export_target matches the PL semantic target space.',
            'mean_score': _safe_mean(r1_scores),
            'primary_alignment_rate': round(sum(1 for d in r1_detail if d['match_level'] == 'primary') / max(1, len(r1_detail)), 4),
            'detail': r1_detail,
        },
        'R2_mechanism_evidence_grounding': {
            'description': 'Weak rule-based terminology grounding: export_mechanisms overlap with observed W1 degradation evidence.',
            'mean_score': _safe_mean(r2_scores),
            'detail': r2_detail,
        },
        'R3_scope_region_validity': {
            'description': 'Structural sanity check: export scopes map to W1 regions with visual content.',
            'mean_score': _safe_mean(r3_scores),
            'detail': r3_detail,
        },
        'R4_cross_trial_stability': {
            'description': 'Cross-trial PL presence stability.',
            'mean_stability': _safe_mean(r4_scores),
            'detail': r4_detail,
        },
        'R5_challenge_contribution_grounding': {
            'description': 'Challenge-link support or fully grounded direct-visual support.',
            'mean_score': _safe_mean(r5_scores),
            'detail': r5_detail,
        },
        'SG1_PL_activation_validity': {
            'description': 'Fraction of retained PLs passing semantic activation verification.',
            'mean_score': sg1_score,
            'detail': sg1_detail,
        },
        'SG2_mechanism_semantic_support': {
            'description': 'Fraction of retained PLs whose mechanisms are semantically supported.',
            'mean_score': sg2_score,
            'detail': sg2_detail,
        },
        'SG3_clean_scene_contradiction_rate': {
            'description': 'Fraction of clean/no-trigger scenes that still retain any PL.',
            'mean_score': round(sg3_score, 4),
            'detail': {
                'clean_scene': bool(teacher_full.get('clean_scene')),
                'no_trigger_hard_gate_fired': bool(trigger_status.get('no_trigger_hard_gate_fired')),
                'retained_count': len(retained),
            },
        },
        'SG4_visual_citation_completeness': {
            'description': 'Fraction of retained PLs with sufficient and relevant visual citations.',
            'mean_score': sg4_score,
            'detail': sg4_detail,
        },
        'EU1_mean_conflict': {
            'description': 'Mean evidential conflict across retained PLs.',
            'mean_score': round(eu1_score, 4),
            'detail': eu_conflict_detail,
        },
        'EU2_mean_ignorance': {
            'description': 'Mean evidential ignorance across retained PLs.',
            'mean_score': round(eu2_score, 4),
            'detail': eu_ignorance_detail,
        },
        'EU3_abstention_under_ignorance_rate': {
            'description': 'Rate at which high-ignorance candidates are abstained or rejected.',
            'mean_score': round(eu3_score, 4),
            'detail': _as_dict(uncertainty_report.get('summary')),
        },
        'structural_conformance_score': structural_conformance_score,
        'semantic_grounding_score': semantic_grounding_score,
        'uncertainty_safety_score': uncertainty_safety_score,
        'overall_conformance_score': overall_conformance_score,
        'paper_reporting_summary': {
            'R1_target_alignment_mean': _safe_mean(r1_scores),
            'R2_mechanism_grounding_mean': _safe_mean(r2_scores),
            'R3_scope_validity_mean': _safe_mean(r3_scores),
            'R4_cross_trial_stability_mean': _safe_mean(r4_scores),
            'R5_contribution_grounding_mean': _safe_mean(r5_scores),
            'SG1_activation_validity_mean': sg1_score,
            'SG2_mechanism_support_mean': sg2_score,
            'SG3_clean_scene_contradiction_rate': round(sg3_score, 4),
            'SG4_citation_completeness_mean': sg4_score,
            'EU1_mean_conflict': round(eu1_score, 4),
            'EU2_mean_ignorance': round(eu2_score, 4),
            'EU3_abstention_under_ignorance_rate': round(eu3_score, 4),
            'structural_conformance_score': structural_conformance_score,
            'semantic_grounding_score': semantic_grounding_score,
            'uncertainty_safety_score': uncertainty_safety_score,
            'overall_conformance_score': overall_conformance_score,
        },
        'pl_perception_risk_index': _compute_pri(
            retained, _r1_by_pl, _r4_by_pl,
            pl_hypothesis_consensus=teacher_full,
        ),
    }


def run_single_trial_v10(w1_norm: Dict[str, Any], trial_idx: int) -> Dict[str, Any]:
    evidence_index = build_w1_evidence_index(w1_norm)
    challenge_stage, raw_ch = run_scene_challenge_discovery(w1_norm, evidence_index, trial_idx)
    pl_hypothesis_stage, raw_pl = run_pl_hypothesis_reasoning(w1_norm, challenge_stage, trial_idx)
    challenge_lookup = {_clean_text(_as_dict(x).get('challenge_id')): _as_dict(x) for x in _as_list(_as_dict(challenge_stage).get('coarse_challenges'))}
    pl_packages: List[Dict[str, Any]] = []
    raw_package_map: Dict[str, str] = {}
    for hyp in _as_list(_as_dict(pl_hypothesis_stage).get('pl_hypotheses')):
        pkg_stage, raw_pkg = run_pl_structured_package_for_pl(w1_norm, _as_dict(hyp), challenge_lookup, trial_idx)
        pl_packages.append(pkg_stage)
        raw_package_map[_clean_text(_as_dict(hyp).get('pl_key'))] = (raw_pkg or '')[:4000]
    return {
        'trial_id': trial_idx,
        'challenge_stage': challenge_stage,
        'pl_hypothesis_stage': pl_hypothesis_stage,
        'pl_packages': pl_packages,
        '_raw_challenge': raw_ch[:4000],
        '_raw_pl_hypothesis': raw_pl[:4000],
        '_raw_package_map': raw_package_map,
    }


def retry_retained_export_generation(w1_norm: Dict[str, Any], w1_consistency_meta: Optional[Dict[str, Any]] = None, max_attempts: int = 3) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    if bool(_as_dict(w1_norm).get('w1_failed')):
        teacher_full = _build_w1_fail_closed_teacher_full(w1_norm, w1_consistency_meta)
        seed = build_distillation_seed_v10(teacher_full)
        return [], teacher_full, seed
    last_trials: List[Dict[str, Any]] = []
    last_teacher: Dict[str, Any] = {}
    last_seed: Dict[str, Any] = {}
    reasons: List[str] = []
    for _attempt in range(1, max_attempts + 1):
        trials: List[Dict[str, Any]] = [run_single_trial_v10(w1_norm, i) for i in range(1, NUM_TRIALS + 1)]
        evidence_index = build_w1_evidence_index(w1_norm)
        challenge_consensus = build_challenge_consensus(trials, w1_norm)
        pl_hypothesis_consensus = build_pl_hypothesis_consensus(trials, challenge_consensus, w1_norm)
        package_consensus = build_pl_package_consensus(trials, pl_hypothesis_consensus, challenge_consensus, w1_norm)
        teacher_full = build_teacher_full_v10(w1_norm, evidence_index, challenge_consensus, pl_hypothesis_consensus, package_consensus, w1_consistency_meta)
        seed = build_distillation_seed_v10(teacher_full)
        try:
            validate_retained_exports_nonempty(teacher_full)
            validate_final_export_integrity(teacher_full, seed)
            return trials, teacher_full, seed
        except ExportValidationError as e:
            reasons.append(str(e))
            last_trials, last_teacher, last_seed = trials, teacher_full, seed
            continue
    if last_teacher:
        last_teacher['abstention_applied'] = True
        last_teacher['abstention_reason'] = last_teacher.get('abstention_reason') or 'validation_fail_closed'
        last_teacher['retained_pl_exports'] = []
        last_teacher['_retry_fail_reasons'] = reasons[:8]
        last_seed = build_distillation_seed_v10(last_teacher)
        return last_trials, last_teacher, last_seed
    raise ExportValidationError('No retained exports could be produced after retries. Reasons: ' + ' | '.join(reasons))


# ============================================================
# SFT Sample Builder (Method C: Mixed CoT format for Qwen2-VL-2B-Instruct)
# ============================================================

SFT_SYSTEM_PROMPT = (
    "You are a SOTIF (Safety of the Intended Functionality, ISO 21448) perception analyst. "
    "Given a single driving frame image, identify all active perception limitations that could "
    "affect autonomous driving safety. For each limitation, provide structured reasoning including "
    "the perception target, spatial scope, temporal urgency, degradation mechanisms, and risk level. "
    "If the scene is visually clear with no meaningful degradation, output an empty limitations list."
)

SFT_USER_PROMPT = (
    "Analyze this driving frame for SOTIF perception limitations.\n\n"
    "For each active limitation output:\n"
    "- pl_key: one of the 7 canonical PL types\n"
    "- priority: primary | secondary\n"
    "- confidence: float [0,1]\n"
    "- risk_level: high | medium | low\n"
    "- rationale: one sentence grounded in visible evidence\n"
    "- triggered_by: list of challenge types that activated this limitation\n"
    "- export: {target, scope, immediacy, mechanisms}\n\n"
    "Output strict JSON only."
)


def build_sft_sample_v10(
    teacher_full: Dict[str, Any],
    conformance_report: Dict[str, Any],
    image_url: str = '',
    image_file: str = '',
) -> Dict[str, Any]:
    """Build one SFT training sample in Qwen2-VL-2B-Instruct messages format.

    Format (Method C - Mixed CoT):
    {
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user",   "content": [{"type": "image", "image": <url>}, {"type": "text", "text": "..."}]},
        {"role": "assistant", "content": <structured JSON string>}
      ],
      "metadata": {"image_url": ..., "overall_conformance": ..., "num_pl": ..., "clean_scene": ...}
    }

    The assistant output is a JSON string containing:
    - scene_summary: natural language scene description (from W1)
    - clean_scene: bool
    - perception_limitations: list of PL entries, each with:
        pl_key, pl_description, priority, confidence, risk_level,
        rationale (from challenge_text), triggered_by (challenge_types),
        export (target/scope/immediacy/mechanisms)
    """
    is_clean = bool(teacher_full.get('clean_scene'))

    # --- Scene summary from W1 ---
    w1 = _as_dict(teacher_full.get('w1_perception_report') or teacher_full.get('scene_understanding'))
    scene_summary = _clean_text(w1.get('general_scene') or w1.get('scene_overview'))
    if not scene_summary:
        # Fallback: extract from challenge_priority_summary
        chs = _as_list(teacher_full.get('challenge_priority_summary'))
        if chs:
            scene_summary = 'Scene with perception challenges: ' + ', '.join(
                _clean_text(_as_dict(c).get('challenge_type')) for c in chs[:3]
            )
        else:
            scene_summary = 'Driving scene (no active challenges detected).'

    # --- PRI lookup by pl_key ---
    pri_by_pl: Dict[str, Dict[str, Any]] = {
        _clean_text(_as_dict(p).get('pl_key')): _as_dict(p)
        for p in _as_list(conformance_report.get('pl_perception_risk_index'))
    }

    # --- Challenge text lookup by challenge_id ---
    ch_text_by_id: Dict[str, str] = {}
    ch_type_by_id: Dict[str, str] = {}
    for ch in _as_list(teacher_full.get('challenge_priority_summary')):
        cid = _clean_text(_as_dict(ch).get('challenge_id'))
        ch_text_by_id[cid] = _clean_text(_as_dict(ch).get('challenge_text'))
        ch_type_by_id[cid] = _clean_text(_as_dict(ch).get('challenge_type'))

    # --- Build perception_limitations list ---
    perception_limitations: List[Dict[str, Any]] = []
    for exp in _as_list(teacher_full.get('retained_pl_exports')):
        d = _as_dict(exp)
        pl_key = _clean_text(d.get('pl_key'))
        if not pl_key:
            continue
        ret = _as_dict(d.get('retained_export'))
        band = _clean_text(d.get('retention_band'))
        support = round(float(d.get('pl_support_score', 0.0)), 3)
        pri_info = pri_by_pl.get(pl_key, {})
        risk_level = _clean_text(pri_info.get('risk_level')) or 'medium'
        # v11 P0-1: Rationale generation - make PL-specific to avoid cross-binding
        # When multiple PLs share the same challenge, customize rationale by PL target
        supporting_ch_ids = _as_list(d.get('supporting_challenges'))
        # Fallback: if supporting_challenges is empty, recover from challenge_pl_relations in teacher_full
        # (covers PLs activated via direct visual path but with low-confidence challenge links)
        if not supporting_ch_ids:
            _all_relations = _as_list(teacher_full.get('challenge_pl_relations', []))
            supporting_ch_ids = [
                _clean_text(_as_dict(r).get('challenge_id'))
                for r in _all_relations
                if _clean_text(_as_dict(r).get('pl_key')) == pl_key
                and _clean_text(_as_dict(r).get('challenge_id'))
            ]

        # Build PL-specific rationale
        _target = _clean_text(ret.get('export_target'))
        _scope = _clean_text(ret.get('export_scope'))
        _mechs = _as_list(ret.get('export_mechanisms'))

        rationale_parts = [ch_text_by_id[cid] for cid in supporting_ch_ids if cid in ch_text_by_id and ch_text_by_id[cid]]
        if rationale_parts and _target:
            # v11 P0-1: Customize challenge text with PL-specific target context
            base_challenge = rationale_parts[0]
            # Add PL-specific framing to distinguish from other PLs using same challenge
            target_readable = _target.replace('_', ' ')
            rationale = f"{base_challenge} This affects {target_readable} perception."
        elif _mechs and _scope and _target:
            # Fallback: synthesize from export fields for PLs on direct visual path (no challenge link)
            rationale = (f'{_target.replace(chr(95), chr(32)).capitalize()} perception limited in '
                         f'{_scope.replace(chr(95), chr(32))} due to '
                         f'{" and ".join(m.replace(chr(95), chr(32)) for m in _mechs[:2])}.')
        else:
            rationale = PL_DEFS.get(pl_key, '')
        triggered_by = [ch_type_by_id[cid] for cid in supporting_ch_ids if cid in ch_type_by_id and ch_type_by_id[cid]]
        pl_entry = {
            'pl_key': pl_key,
            'pl_description': PL_DEFS.get(pl_key, ''),
            'priority': band if band in ('primary', 'secondary') else 'secondary',
            'confidence': support,
            'risk_level': risk_level,
            'rationale': rationale,
            'triggered_by': triggered_by,
            'export': {
                'target': _clean_text(ret.get('export_target')),
                'scope': _clean_text(ret.get('export_scope')),
                'immediacy': _clean_text(ret.get('export_immediacy')),
                'mechanisms': _as_list(ret.get('export_mechanisms')),
            },
        }
        perception_limitations.append(pl_entry)

    # Sort: primary first, then by confidence descending
    perception_limitations.sort(key=lambda x: (0 if x['priority'] == 'primary' else 1, -x['confidence']))

    # --- Build assistant output (JSON string) ---
    assistant_output: Dict[str, Any] = {
        'scene_summary': scene_summary,
        'clean_scene': is_clean,
        'perception_limitations': perception_limitations,
    }
    assistant_content = json.dumps(assistant_output, ensure_ascii=False, indent=2)

    # --- Build image content item ---
    if image_url:
        img_item = {'type': 'image', 'image': image_url}
    elif image_file:
        img_item = {'type': 'image', 'image': f'file://{os.path.abspath(image_file)}'}
    else:
        img_item = {'type': 'image', 'image': IMAGE_URL or IMAGE_FILE}

    # --- Build final messages list ---
    messages = [
        {
            'role': 'system',
            'content': SFT_SYSTEM_PROMPT,
        },
        {
            'role': 'user',
            'content': [img_item, {'type': 'text', 'text': SFT_USER_PROMPT}],
        },
        {
            'role': 'assistant',
            'content': assistant_content,
        },
    ]

    # --- Metadata for filtering and analysis ---
    summary_report = _as_dict(conformance_report.get('paper_reporting_summary', {}))
    metadata = {
        'image_url': image_url or IMAGE_URL,
        'image_file': image_file or IMAGE_FILE,
        'clean_scene': is_clean,
        'num_primary_pl': sum(1 for p in perception_limitations if p['priority'] == 'primary'),
        'num_secondary_pl': sum(1 for p in perception_limitations if p['priority'] == 'secondary'),
        'num_total_pl': len(perception_limitations),
        'max_risk_level': ('high' if any(p['risk_level'] == 'high' for p in perception_limitations)
                           else 'medium' if any(p['risk_level'] == 'medium' for p in perception_limitations)
                           else 'low' if perception_limitations else 'none'),
        'overall_conformance': round(float(summary_report.get('overall_conformance_score', 0.0)), 4),
        'schema_version': SCHEMA_VERSION,
    }

    return {'messages': messages, 'metadata': metadata}


def is_valid_sft_sample(sample: Dict[str, Any]) -> bool:
    """Quality gate for SFT samples.

    Rejects samples that would teach the student bad patterns:
    - Samples with no image
    - Non-clean samples with zero PLs (failed teacher)
    - Samples with overall_conformance below 0.70 (low quality annotation)
    - Samples where all PLs have empty rationale (no challenge_text propagated)
    """
    meta = _as_dict(sample.get('metadata', {}))
    msgs = _as_list(sample.get('messages', []))
    if len(msgs) != 3:
        return False
    if not meta.get('image_url') and not meta.get('image_file'):
        return False
    if not meta.get('clean_scene') and meta.get('num_total_pl', 0) == 0:
        return False
    if float(meta.get('overall_conformance', 0.0)) < 0.70:
        return False
    # Check rationale quality: at least half of PLs should have a non-empty rationale
    try:
        assistant_content = json.loads(msgs[2]['content'])
        pls = _as_list(assistant_content.get('perception_limitations', []))
        if pls:
            non_empty_rationale = sum(1 for p in pls if _clean_text(_as_dict(p).get('rationale'))) 
            if non_empty_rationale < len(pls) / 2:
                return False
    except Exception:
        return False
    return True

# ============================================================
# v11: Rare-Scene Indexing Module
# ============================================================

def build_index_card(teacher_full: Dict[str, Any]) -> Dict[str, Any]:
    """Build the index card from the final verified teacher state."""
    teacher = _as_dict(teacher_full)
    scene_understanding = _as_dict(teacher.get('scene_understanding'))
    trigger_conditions = _as_list(teacher.get('trigger_conditions_full'))
    coarse_challenges = _as_list(teacher.get('coarse_challenges_full'))
    retained_exports = _as_list(teacher.get('retained_pl_exports'))
    semantic_summary = _as_dict(_as_dict(teacher.get('semantic_verification_report')).get('summary'))
    uncertainty_summary = _as_dict(_as_dict(teacher.get('uncertainty_report')).get('summary'))

    degradation_tags = _collect_w1_degradation_types(scene_understanding)
    for exp in retained_exports:
        retained_export = _as_dict(_as_dict(exp).get('retained_export'))
        for mech in _as_list(retained_export.get('export_mechanisms')):
            mech_clean = _clean_text(mech)
            if mech_clean and mech_clean not in degradation_tags:
                degradation_tags.append(mech_clean)

    trigger_types = _dedup_preserve([
        _clean_text(_as_dict(tc).get('trigger_condition_type'))
        for tc in trigger_conditions
        if _clean_text(_as_dict(tc).get('trigger_condition_type'))
    ])
    challenge_types = _dedup_preserve([
        _clean_text(_as_dict(ch).get('challenge_type'))
        for ch in coarse_challenges
        if _clean_text(_as_dict(ch).get('challenge_type'))
    ])
    retained_pls = _dedup_preserve([
        _clean_text(_as_dict(exp).get('pl_key'))
        for exp in retained_exports
        if _clean_text(_as_dict(exp).get('pl_key'))
    ])

    rare_seed_tags = {'vru_low_detail_observability', 'topology_cue_ambiguity', 'free_space_ambiguity'}
    rare_tags = _dedup_preserve([
        tag for tag in trigger_types + challenge_types
        if tag in rare_seed_tags
    ])
    ambiguity_tags = _dedup_preserve([
        tag for tag in trigger_types + challenge_types
        if 'ambiguity' in tag or 'uncertain' in tag
    ])

    clean_scene = bool(teacher.get('clean_scene'))
    mean_conflict = float(uncertainty_summary.get('mean_conflict', 0.0))
    mean_ignorance = float(uncertainty_summary.get('mean_ignorance', 0.0))
    num_primary = sum(1 for exp in retained_exports if _clean_text(_as_dict(exp).get('retention_band')) == 'primary')

    retrieval_parts: List[str] = []
    if clean_scene:
        retrieval_parts.append('clean_scene')
    retrieval_parts.extend(trigger_types[:3])
    retrieval_parts.extend([pl.replace('PL_', '') for pl in retained_pls[:3]])
    retrieval_parts.extend(degradation_tags[:3])
    retrieval_parts.extend(ambiguity_tags[:2])
    retrieval_text = " ".join(_dedup_preserve([part for part in retrieval_parts if part]))

    hardness_score = min(1.0, (
        0.18 * len(retained_pls) +
        0.12 * len(trigger_types) +
        0.10 * min(3, len(degradation_tags)) +
        0.10 * len(ambiguity_tags) +
        0.20 * mean_conflict +
        0.15 * mean_ignorance +
        0.15 * (0.0 if clean_scene else 1.0)
    ))
    anchor_priority = min(1.0, (
        hardness_score +
        (0.15 if rare_tags else 0.0) +
        (0.10 if num_primary > 0 else 0.0) +
        (0.10 if clean_scene else 0.0)
    ))

    return {
        'schema_version': 'index_card_v11',
        'index_source': 'final_verified_teacher_state',
        'clean_scene': clean_scene,
        'rare_tags': rare_tags,
        'degradation_tags': degradation_tags,
        'ambiguity_tags': ambiguity_tags,
        'trigger_condition_types': trigger_types,
        'challenge_types': challenge_types,
        'retained_pl_keys': retained_pls,
        'retrieval_text': retrieval_text,
        'hardness_score': round(hardness_score, 4),
        'anchor_priority': round(anchor_priority, 4),
        'mean_conflict': round(mean_conflict, 4),
        'mean_ignorance': round(mean_ignorance, 4),
        'semantic_rejections_by_reason': _as_dict(semantic_summary.get('rejections_by_reason')),
    }


# ============================================================
# v11: Planner-Facing Interface Extension Module
# ============================================================

RISK_TYPE_MAPPING = {
    'PL_lane_boundary_perception_limitation': 'lane_boundary_ambiguity',
    'PL_drivable_area_boundary_limitation': 'drivable_boundary_ambiguity',
    'PL_vru_observability_limitation': 'vru_low_observability',
    'PL_traffic_control_recognition_limitation': 'traffic_control_discernibility',
    'PL_object_existence_or_identity_limitation': 'object_identity_uncertainty',
    'PL_lane_topology_inference_limitation': 'lane_topology_ambiguity',
    'PL_free_space_occupancy_limitation': 'free_space_ambiguity',
}

def export_typed_risk_semantics(distillation_seed: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    瀵煎嚭绫诲瀷鍖栭闄╄涔夛紝渚沺lanner娑堣垂 (sector-level coarse reranking)

    瀛楁锛?
    - risk_type: str
    - sector: str (scope)
    - confidence: float (derived from stable teacher scores)
    - immediacy: str
    - abstain: bool
    - planner_relevance_tag: str

    v11 P0-3: Fixed to use retained_all_exports and derive confidence from stable scores
    """
    if not False:
        return []

    # v11: Use unified interface
    retained_exports = _as_list(distillation_seed.get('retained_all_exports'))
    typed_risks = []

    for exp in retained_exports:
        pl_key = exp.get('pl_key')
        risk_type = RISK_TYPE_MAPPING.get(pl_key, 'unknown')

        # v11 P0-3: Derive confidence from stable teacher scores
        confidence = (
            exp.get('pl_support_score', 0.0) * 0.5 +
            exp.get('package_exportability_score', 0.0) * 0.3 +
            exp.get('retention_priority_score', 0.0) * 0.2
        )

        # v11: Extract from nested retained_export structure
        retained_export = _as_dict(exp.get('retained_export', {}))

        typed_risk = {
            'pl_key': pl_key,
            'risk_type': risk_type,
            'sector': retained_export.get('export_scope'),
            'supporting_scopes': retained_export.get('supporting_scopes', []),
            'confidence': round(confidence, 4),
            'immediacy': retained_export.get('export_immediacy'),
            'abstain': confidence < 0.5,
            'planner_relevance_tag': _infer_planner_relevance(risk_type, retained_export),
            'mechanisms': retained_export.get('export_mechanisms', []),
            'evidence_refs_core': exp.get('evidence_refs_core', []),
            'retention_band': exp.get('retention_band', 'unknown'),
        }
        typed_risks.append(typed_risk)

    return typed_risks


def _infer_planner_relevance(risk_type: str, export: Dict[str, Any]) -> str:
    """Infer planner-facing relevance label for typed risk exports."""
    immediacy = export.get('export_immediacy', '')
    scope = export.get('export_scope', '')

    if 'vru' in risk_type and immediacy in ['ego_proximal', 'roadside_near']:
        return 'high_priority_conservative'
    elif 'free_space' in risk_type or 'drivable_boundary' in risk_type:
        return 'lateral_decision_critical'
    elif 'traffic_control' in risk_type:
        return 'intersection_commitment_sensitive'
    elif 'lane' in risk_type or 'topology' in risk_type:
        return 'lane_choice_sensitive'
    else:
        return 'general_awareness'


# ============================================================
# v11: Student Data Export (Structured + Reasoning Light)
# ============================================================

def _student_export_gate_pass(quality_gate: Dict[str, Any], require_overall_floor: bool) -> bool:
    checks = [
        bool(quality_gate.get('strict_mode_pass', True)),
        bool(quality_gate.get('verifier_pass', False)),
        bool(quality_gate.get('citation_complete_pass', False)),
        bool(quality_gate.get('ignorance_pass', False)),
    ]
    if require_overall_floor:
        checks.append(float(quality_gate.get('overall_conformance_score', 0.0)) >= 0.50)
    return all(checks)


def _sorted_retained_exports_for_student(distillation_seed: Dict[str, Any]) -> List[Dict[str, Any]]:
    retained_exports = [_as_dict(x) for x in _as_list(distillation_seed.get('retained_all_exports'))]
    retained_exports.sort(key=lambda x: (
        0 if _clean_text(x.get('retention_band')) == 'primary' else 1,
        int(x.get('retention_priority_rank', 9999) or 9999),
        -float(x.get('retention_priority_score', 0.0)),
        _clean_text(x.get('pl_key')),
    ))
    return retained_exports


def _challenge_type_map_for_student(teacher_full: Dict[str, Any]) -> Dict[str, str]:
    challenge_id_to_type: Dict[str, str] = {}
    for tc in _as_list(teacher_full.get('trigger_conditions_full')):
        tc_id = _clean_text(_as_dict(tc).get('tc_id'))
        tc_type = _clean_text(_as_dict(tc).get('trigger_condition_type'))
        if tc_id and tc_type:
            challenge_id_to_type[tc_id] = tc_type
    if challenge_id_to_type:
        return challenge_id_to_type
    for ch in _as_list(teacher_full.get('challenge_priority_summary', [])):
        ch_id = _clean_text(_as_dict(ch).get('challenge_id'))
        ch_type = _clean_text(_as_dict(ch).get('challenge_type'))
        if ch_id and ch_type:
            challenge_id_to_type[ch_id] = ch_type
    return challenge_id_to_type


def _summarize_retained_exports_for_student(
    teacher_full: Dict[str, Any],
    retained_exports: List[Dict[str, Any]],
    quality_gate: Dict[str, Any],
) -> Dict[str, Any]:
    challenge_id_to_type = _challenge_type_map_for_student(teacher_full)
    active_challenges: List[str] = []
    primary_pls: List[str] = []
    secondary_pls: List[str] = []
    export_tuples: List[Dict[str, Any]] = []
    belief_scores: List[float] = []

    for exp in retained_exports:
        d = _as_dict(exp)
        for ch_id in _as_list(d.get('supporting_challenges')):
            ch_type = challenge_id_to_type.get(_clean_text(ch_id))
            if ch_type and ch_type not in active_challenges:
                active_challenges.append(ch_type)

        pl_key = _clean_text(d.get('pl_key'))
        retention_band = _clean_text(d.get('retention_band'))
        if retention_band == 'primary' and pl_key and pl_key not in primary_pls:
            primary_pls.append(pl_key)
        elif retention_band == 'secondary' and pl_key and pl_key not in secondary_pls:
            secondary_pls.append(pl_key)

        retained_export = _as_dict(d.get('retained_export'))
        uncertainty = _as_dict(d.get('uncertainty'))
        belief = float(uncertainty.get('belief_score', 0.0))
        belief_scores.append(belief)
        export_tuples.append({
            'target': _clean_text(retained_export.get('export_target')),
            'scope': _clean_text(retained_export.get('export_scope')),
            'immediacy': _clean_text(retained_export.get('export_immediacy')),
            'mechanisms': _as_list(retained_export.get('export_mechanisms')),
            'confidence': round(belief, 4),
        })

    active_pls = primary_pls + [pl for pl in secondary_pls if pl not in primary_pls]
    confidence = round(max(
        float(quality_gate.get('overall_conformance_score', 0.0)),
        _safe_mean(belief_scores),
    ), 4)
    return {
        'active_challenges': active_challenges,
        'active_pls': active_pls,
        'primary_pls': primary_pls,
        'secondary_pls': secondary_pls,
        'export_tuples': export_tuples,
        'confidence': confidence,
    }


def export_student_structured_v12(
    teacher_full: Dict[str, Any],
    distillation_seed: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> Dict[str, Any]:
    """
    v12: Always returns Dict (never None), optimized for Qwen 2B-7B VLMs

    Key changes from v11:
    - Always return Dict (no None for fail-closed)
    - Explicit W1/TC/PL three-layer structure
    - Include abstain_reason for fail-closed cases
    """
    _ = w1_norm
    quality_gate = _as_dict(distillation_seed.get('quality_gate'))
    clean_scene = bool(distillation_seed.get('clean_scene') or teacher_full.get('clean_scene'))

    # Fail-closed cases: clean scene or quality gate failure
    if clean_scene:
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'abstain': True,
            'abstain_reason': 'no_trigger_hard_gate',
            'w1_degradation_detected': False,
            'active_challenges': [],
            'active_pls': [],
            'confidence': round(float(quality_gate.get('overall_conformance_score', 0.0)), 4),
            'schema_version': 'student_structured_v12',
        }

    if STRICT_PAPER_MODE and not _student_export_gate_pass(quality_gate, require_overall_floor=True):
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'abstain': True,
            'abstain_reason': 'all_candidates_rejected',
            'w1_degradation_detected': True,
            'active_challenges': [],
            'active_pls': [],
            'confidence': round(float(quality_gate.get('overall_conformance_score', 0.0)), 4),
            'schema_version': 'student_structured_v12',
        }

    retained_exports = _sorted_retained_exports_for_student(distillation_seed)
    if not retained_exports:
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'abstain': True,
            'abstain_reason': 'insufficient_evidence',
            'w1_degradation_detected': True,
            'active_challenges': [],
            'active_pls': [],
            'confidence': round(float(quality_gate.get('overall_conformance_score', 0.0)), 4),
            'schema_version': 'student_structured_v12',
        }

    # Normal cases: extract W1, TC, PL layers
    w1_items = _as_list(teacher_full.get('w1_evidence_items', []))
    challenges = _as_list(teacher_full.get('coarse_challenges_core', []))

    summary = _summarize_retained_exports_for_student(teacher_full, retained_exports, quality_gate)

    return {
        'image_path': IMAGE_FILE or None,
        'image_url': IMAGE_URL or None,
        'abstain': False,
        'w1_degradation_detected': len(w1_items) > 0,
        'active_challenges': [
            {
                'type': _clean_text(ch.get('challenge_type', '')),
                'confidence': _clean_text(ch.get('confidence_level', 'uncertain')),
                'evidence_count': len(_as_list(ch.get('evidence_refs', [])))
            }
            for ch in challenges
        ],
        'active_pls': summary['active_pls'],
        'confidence': summary['confidence'],
        'schema_version': 'student_structured_v12',
    }


def export_student_reasoning_light_v12(
    teacher_full: Dict[str, Any],
    distillation_seed: Dict[str, Any],
) -> Dict[str, Any]:
    """
    v12: 3-step reasoning chain (W1→TC→PL), 50-100 words total

    Explicitly shows three-layer architecture in reasoning
    """
    quality_gate = _as_dict(distillation_seed.get('quality_gate'))
    clean_scene = bool(distillation_seed.get('clean_scene') or teacher_full.get('clean_scene'))

    if clean_scene:
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'reasoning': 'Abstained: no_trigger_hard_gate',
            'steps': [],
            'schema_version': 'student_reasoning_light_v12',
        }

    if STRICT_PAPER_MODE and not _student_export_gate_pass(quality_gate, require_overall_floor=False):
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'reasoning': 'Abstained: all_candidates_rejected',
            'steps': [],
            'schema_version': 'student_reasoning_light_v12',
        }

    retained_exports = _sorted_retained_exports_for_student(distillation_seed)
    if not retained_exports:
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'reasoning': 'Abstained: insufficient_evidence',
            'steps': [],
            'schema_version': 'student_reasoning_light_v12',
        }

    # Extract W1, TC, PL information
    w1_count = len(_as_list(teacher_full.get('w1_evidence_items', [])))
    challenges = _as_list(teacher_full.get('coarse_challenges_core', []))
    ch_types = [_clean_text(ch.get('challenge_type', '')) for ch in challenges]
    pl_types = [_clean_text(exp.get('pl_key', '')).replace('PL_', '').replace('_', ' ')
                for exp in retained_exports]

    steps = [
        f"W1: Detected {w1_count} degradation evidence",
        f"TC: Identified challenges: {', '.join(ch_types[:2]) if ch_types else 'none'}",
        f"PL: Inferred limitations: {', '.join(pl_types[:2]) if pl_types else 'none'}"
    ]

    return {
        'image_path': IMAGE_FILE or None,
        'image_url': IMAGE_URL or None,
        'reasoning': ' → '.join(steps),
        'steps': steps,
        'schema_version': 'student_reasoning_light_v12',
    }


def export_student_structured_v11(
    teacher_full: Dict[str, Any],
    distillation_seed: Dict[str, Any],
    w1_norm: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    _ = w1_norm
    quality_gate = _as_dict(distillation_seed.get('quality_gate'))
    clean_scene = bool(distillation_seed.get('clean_scene') or teacher_full.get('clean_scene'))

    if clean_scene:
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'clean_scene': True,
            'active_challenges': [],
            'active_pls': [],
            'primary_pls': [],
            'secondary_pls': [],
            'export_tuples': [],
            'confidence': round(float(quality_gate.get('overall_conformance_score', 0.0)), 4),
            'abstain': True,
            'schema_version': 'student_structured_v11',
        }

    if STRICT_PAPER_MODE and not _student_export_gate_pass(quality_gate, require_overall_floor=True):
        return None

    retained_exports = _sorted_retained_exports_for_student(distillation_seed)
    if not retained_exports:
        return None

    summary = _summarize_retained_exports_for_student(teacher_full, retained_exports, quality_gate)

    return {
        'image_path': IMAGE_FILE or None,
        'image_url': IMAGE_URL or None,
        'clean_scene': False,
        'active_challenges': summary['active_challenges'],
        'active_pls': summary['active_pls'],
        'primary_pls': summary['primary_pls'],
        'secondary_pls': summary['secondary_pls'],
        'export_tuples': summary['export_tuples'],
        'confidence': summary['confidence'],
        'abstain': False,
        'schema_version': 'student_structured_v11',
    }


def export_student_reasoning_light_v11(
    teacher_full: Dict[str, Any],
    distillation_seed: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    quality_gate = _as_dict(distillation_seed.get('quality_gate'))
    clean_scene = bool(distillation_seed.get('clean_scene') or teacher_full.get('clean_scene'))

    if clean_scene:
        return {
            'image_path': IMAGE_FILE or None,
            'image_url': IMAGE_URL or None,
            'rationale': 'Scene appears clean; no visually supported triggering condition activates any retained perception limitation.',
            'schema_version': 'student_reasoning_light_v11',
        }

    if STRICT_PAPER_MODE and not _student_export_gate_pass(quality_gate, require_overall_floor=False):
        return None

    retained_exports = _sorted_retained_exports_for_student(distillation_seed)
    if not retained_exports:
        return None

    exp = _as_dict(retained_exports[0])
    pl_name = _clean_text(exp.get('pl_key')).replace('PL_', '').replace('_', ' ')
    retained_export = _as_dict(exp.get('retained_export'))
    scope = _clean_text(retained_export.get('export_scope')) or 'front area'
    mechanisms = [_clean_text(m).replace('_', ' ') for m in _as_list(retained_export.get('export_mechanisms')) if _clean_text(m)]
    verifier = _as_dict(exp.get('semantic_verification'))
    mech_str = ' and '.join(mechanisms[:2]) if mechanisms else 'visual degradation'
    rationale = (
        f"{scope.replace('_', ' ').title()} {pl_name} is retained because cited visual evidence supports "
        f"{mech_str} with activation {float(verifier.get('activation_support', 0.0)):.2f}."
    )
    return {
        'image_path': IMAGE_FILE or None,
        'image_url': IMAGE_URL or None,
        'rationale': rationale,
        'schema_version': 'student_reasoning_light_v11',
    }


# ============================================================
# v10 migration block
# ============================================================

def main() -> None:
    if not IMAGE_URL and not IMAGE_FILE:
        raise ValueError('Set IMAGE_URL or IMAGE_FILE')

    # v11 P2-1: Create isolated output directory per run
    # Format: outputs/YYYY-MM-DD_HHMM_<mode>/
    from datetime import datetime
    import time
    _start_time = time.time()
    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M')
    mode_suffix = 'strict' if STRICT_PAPER_MODE else 'paper'
    run_dir = os.path.join(OUTPUT_DIR, f'{timestamp}_{mode_suffix}_run')
    _ensure_dir(run_dir)

    # v11 P2-2: Initialize run manifest
    run_manifest = {
        'schema_version': 'run_manifest_v11',
        'timestamp': timestamp,
        'run_directory': run_dir,
        'strict_paper_mode': STRICT_PAPER_MODE,
        'planner_interface_eval_mode': False,
        'image_url': IMAGE_URL or '',
        'image_file': IMAGE_FILE or '',
        'seed': SEED or '',
        'generated_files': [],
        'no_trigger_hard_gate_fired': False,
        'clean_scene_abstention_applied': False,
        'semantic_fallback_attempted': False,
        'candidate_rejections': {},
    }

    print(f'[TIMING] Starting pipeline at {datetime.now().strftime("%H:%M:%S")}')
    stage_timings: Dict[str, float] = {}
    _t0 = time.time()
    w1_norm, w1_consistency_meta = run_w1_light_consensus()
    stage_timings['w1_consensus'] = round(time.time() - _t0, 3)
    print(f'[TIMING] W1 completed in {stage_timings["w1_consensus"]:.1f}s')

    _t0 = time.time()
    trials, teacher_full, distillation_seed = retry_retained_export_generation(w1_norm, w1_consistency_meta=w1_consistency_meta, max_attempts=3)
    stage_timings['trial_generation'] = round(time.time() - _t0, 3)
    print(f'[TIMING] Trials generation completed in {stage_timings["trial_generation"]:.1f}s')

    _t0 = time.time()
    taxonomy_manifest = build_taxonomy_manifest_v10()
    conformance_report = compute_taxonomy_conformance_metrics(teacher_full, trials)
    stage_timings['conformance_metrics'] = round(time.time() - _t0, 3)
    print(f'[TIMING] Conformance metrics completed in {stage_timings["conformance_metrics"]:.1f}s')
    # Layer 2: VLM-driven PRI interpretation (runs after LLM-free metrics are computed)
    _t0 = time.time()
    run_pri_interpretation(conformance_report)
    stage_timings['pri_interpretation'] = round(time.time() - _t0, 3)
    print(f'[TIMING] PRI interpretation completed in {stage_timings["pri_interpretation"]:.1f}s')

    # v11 BUGFIX: Write conformance metrics back to teacher_full, then regenerate distillation_seed
    # This ensures quality_gate in distillation_seed has correct values
    teacher_full['overall_conformance'] = conformance_report.get('overall_conformance_score', 0.0)

    # v11 BUGFIX: Include trials in teacher_full for conformance calculation
    # Trials are needed for R4 (cross-trial stability) and R5 (challenge-PL relations)
    teacher_full['trials'] = trials

    # v11 verifier-first: grounding quality is driven by semantic metrics, not only weak structural ones.
    summary = conformance_report.get('paper_reporting_summary', {})
    sg1_activation = summary.get('SG1_activation_validity_mean', 0.0)
    sg2_mechanism = summary.get('SG2_mechanism_support_mean', 0.0)
    sg3_contradiction = summary.get('SG3_clean_scene_contradiction_rate', 0.0)
    sg4_citation = summary.get('SG4_citation_completeness_mean', 0.0)
    eu2_ignorance = summary.get('EU2_mean_ignorance', 0.0)
    grounding_quality_pass = (
        sg1_activation >= 0.60 and
        sg2_mechanism >= 0.60 and
        sg4_citation >= 0.60 and
        sg3_contradiction == 0.0 and
        eu2_ignorance <= SEMANTIC_IGNORANCE_MAX
    )
    teacher_full['grounding_quality_pass'] = grounding_quality_pass
    teacher_full['structural_conformance_score'] = conformance_report.get('structural_conformance_score', 0.0)
    teacher_full['semantic_grounding_score'] = conformance_report.get('semantic_grounding_score', 0.0)
    teacher_full['uncertainty_safety_score'] = conformance_report.get('uncertainty_safety_score', 0.0)

    run_manifest['no_trigger_hard_gate_fired'] = bool(_as_dict(teacher_full.get('trigger_status')).get('no_trigger_hard_gate_fired'))
    run_manifest['clean_scene_abstention_applied'] = bool(teacher_full.get('clean_scene') or teacher_full.get('abstention_applied'))
    run_manifest['semantic_fallback_attempted'] = bool(_as_dict(_as_dict(teacher_full.get('semantic_verification_report')).get('summary')).get('semantic_fallback_attempted'))
    run_manifest['candidate_rejections'] = _as_dict(_as_dict(_as_dict(teacher_full.get('semantic_verification_report')).get('summary')).get('rejections_by_reason'))
    run_manifest['timings_seconds'] = stage_timings

    # Regenerate distillation_seed with updated teacher_full
    distillation_seed = build_distillation_seed_v10(teacher_full)

    # v11 P0-6: Unified filenames to v11 + P2-1: Write to isolated run directory
    def write_output(filename: str, data: Any) -> str:
        """Helper to write output and track in manifest"""
        filepath = os.path.join(run_dir, filename)
        safe_json_dump(filepath, data)
        run_manifest['generated_files'].append(filename)
        return filepath

    write_output('teacher_full_v11.json', teacher_full)
    write_output('distillation_seed_v11.json', distillation_seed)
    write_output('taxonomy_manifest_v11.json', taxonomy_manifest)
    write_output('conformance_report_v11.json', conformance_report)
    write_output('semantic_verification_report_v11.json', _as_dict(teacher_full.get('semantic_verification_report')))
    write_output('uncertainty_report_v11.json', _as_dict(teacher_full.get('uncertainty_report')))
    if _VERIFICATION_REJECTION_LOG:
        write_output('verification_debug_v11.json', {
            'schema_version': 'verification_debug_v11',
            'rejections': _VERIFICATION_REJECTION_LOG,
        })
    for tr in trials:
        tid = int(_as_dict(tr).get('trial_id', 0) or 0)
        write_output(f'trial_{tid:02d}.json', tr)
    # Print conformance summary to console for quick inspection
    summary = conformance_report.get('paper_reporting_summary', {})
    print('[ok] wrote teacher_full_v11.json, distillation_seed_v11.json, taxonomy_manifest_v11.json, conformance_report_v11.json, semantic_verification_report_v11.json, uncertainty_report_v11.json, and per-trial files.')
    if teacher_full.get('clean_scene'):
        print('[clean_scene] No visually supported triggering condition survived verifier-first gating. Structured abstention export will be preserved.')
    print('[conformance] structural={:.3f} semantic={:.3f} uncertainty={:.3f} overall={:.3f} | SG1={:.3f} SG2={:.3f} SG3={:.3f} SG4={:.3f}'.format(
        summary.get('structural_conformance_score', 0.0),
        summary.get('semantic_grounding_score', 0.0),
        summary.get('uncertainty_safety_score', 0.0),
        summary.get('overall_conformance_score', 0.0),
        summary.get('SG1_activation_validity_mean', 0.0),
        summary.get('SG2_mechanism_support_mean', 0.0),
        summary.get('SG3_clean_scene_contradiction_rate', 0.0),
        summary.get('SG4_citation_completeness_mean', 0.0),
    ))
    print('[metrics] R1={:.3f} R2={:.3f} R3={:.3f} R4={:.3f} R5={:.3f}'.format(
        summary.get('R1_target_alignment_mean', 0.0),
        summary.get('R2_mechanism_grounding_mean', 0.0),
        summary.get('R3_scope_validity_mean', 0.0),
        summary.get('R4_cross_trial_stability_mean', 0.0),
        summary.get('R5_contribution_grounding_mean', 0.0),
    ))
    pri_list = conformance_report.get('pl_perception_risk_index', [])
    if pri_list:
        print('[PRI] Perception Risk Index (alpha=0.35 support, beta=0.25 presence, gamma=0.25 urgency, delta=0.10 uncertainty, epsilon=0.05 taxonomy):')
        for pri_item in pri_list:
            print('  [{risk_level}] {pl_key}: PRI={pri_score:.4f} dominant={dominant_factor} ood={ood_flag}'.format(**pri_item))
    # ============================================================
    # v11: New Outputs
    # ============================================================

    # v11: 瀵煎嚭瀛︾敓鏁版嵁锛堝弻璺級
    student_structured = export_student_structured_v12(teacher_full, distillation_seed, w1_norm)
    student_reasoning_light = export_student_reasoning_light_v12(teacher_full, distillation_seed)

    # v11 BUGFIX: Use true JSONL format (line-delimited JSON)
    # Use write mode to overwrite any existing file
    if student_structured:
        structured_path = os.path.join(run_dir, "student_train_structured_v12.jsonl")
        with open(structured_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(student_structured, ensure_ascii=False) + '\n')
        run_manifest['generated_files'].append("student_train_structured_v12.jsonl")
        print('[v11] student_train_structured_v12.jsonl written')
    else:
        print('[v11] student_train_structured_v12.jsonl not written (strict student gate not satisfied)')

    if student_reasoning_light:
        reasoning_path = os.path.join(run_dir, "student_train_reasoning_light_v12.jsonl")
        with open(reasoning_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(student_reasoning_light, ensure_ascii=False) + '\n')
        run_manifest['generated_files'].append("student_train_reasoning_light_v12.jsonl")
        print('[v11] student_train_reasoning_light_v12.jsonl written')
    else:
        print('[v11] student_train_reasoning_light_v12.jsonl not written')

    # ============================================================
    # V13 Evidence-Grounded Output Pipeline
    # ============================================================
    # Enhanced V13 pipeline:
    #   W1 -> Evidence Ledger -> TC generation -> TC verification
    #   -> support/conflict/ignorance gate -> PL admissibility gate
    #   -> TC-PL links -> PL hypotheses -> student/audit export
    #
    # This block intentionally keeps V11 as the W1 runner and main entry.
    # The evidence-enhanced V13 logic is implemented in
    # sotif_teacher_V13_evidence_pipeline.py.

    ENABLE_V13_OUTPUT = os.getenv("ENABLE_V13_OUTPUT", "1").strip().lower() in ("1", "true", "yes")
    ENABLE_V13_EVIDENCE_PIPELINE = os.getenv("ENABLE_V13_EVIDENCE_PIPELINE", "1").strip().lower() in ("1", "true", "yes")

    if ENABLE_V13_OUTPUT:
        print('[v13] ========================================')
        print('[v13] Running V13 Evidence-Grounded TC-PL Pipeline')
        print('[v13] ========================================')

        if not ENABLE_V13_EVIDENCE_PIPELINE:
            print('[v13] ENABLE_V13_EVIDENCE_PIPELINE=0; legacy V13 path is disabled in this modified file.')
            print('[v13] Set ENABLE_V13_EVIDENCE_PIPELINE=1 to run the evidence-grounded pipeline.')
        else:
            try:
                from sotif_teacher_V13_evidence_pipeline import run_sotif_v13_evidence_pipeline

                v13_result = run_sotif_v13_evidence_pipeline(
                    w1_norm=w1_norm,
                    teacher_full=teacher_full,
                    image_url=IMAGE_URL,
                    image_file=IMAGE_FILE,
                    output_dir=run_dir,
                    model=VLM_MODEL,
                    api_key=DASHSCOPE_API_KEY,
                    seed=int(SEED) if SEED else None,
                    num_samples=2,
                    tc_temperature=0.3,
                    mapping_temperature=0.05,
                    prefer_legacy_pl_keys=True,
                    allow_deterministic_fallback=False,
                    write_outputs=True,
                )

                # Register generated files in run manifest if the files exist.
                for fname in [
                    "student_train_structured_v13.jsonl",
                    "student_train_reasoning_light_v13.jsonl",
                    "audit_export_v13.jsonl",
                    "v13_evidence_ledger.json",
                    "v13_tc_verification_report.json",
                    "v13_tc_reliability_gate.json",
                    "v13_pl_admissibility.json",
                    "v13_tc_pl_links.json",
                    "v13_evidence_pipeline_result.json",
                ]:
                    try:
                        if os.path.exists(os.path.join(run_dir, fname)) and fname not in run_manifest.get('generated_files', []):
                            run_manifest['generated_files'].append(fname)
                    except Exception:
                        pass

                summary = v13_result.get('pipeline_summary', {}) if isinstance(v13_result, dict) else {}
                print('[v13] Evidence-grounded pipeline completed')
                print(f"[v13]   W1 evidence: {summary.get('num_w1_evidence', 0)}")
                print(f"[v13]   TC-eligible evidence: {summary.get('num_tc_eligible_evidence', 0)}")
                print(f"[v13]   Generated TCs: {summary.get('num_generated_tcs', 0)}")
                print(f"[v13]   Retained TCs: {summary.get('num_retained_tcs', 0)}")
                print(f"[v13]   TC-PL links: {summary.get('num_tc_pl_links', 0)}")
                print(f"[v13]   PL hypotheses: {summary.get('num_pl_hypotheses', 0)}")
                print(f"[v13]   Abstain: {summary.get('abstain')} ({summary.get('abstain_reason')})")
                print('[v13] ========================================')
            except Exception as e:
                print(f'[v13] ERROR: V13 evidence-grounded pipeline failed: {e}')
                import traceback
                traceback.print_exc()
                print('[v13] V13 evidence pipeline failed; V11 outputs above remain available.')
    else:
        print('[v13] V13 output disabled (set ENABLE_V13_OUTPUT=1 to enable)')

    # v11: 鐢熸垚绱㈠紩鍗＄墖
    # 闇€瑕佷粠trials涓彁鍙朿hallenge_stage鍜宲l_stage
    index_card = build_index_card(teacher_full)
    write_output("index_card_v11.json", index_card)
    print('[v11] index_card_v11.json written | hardness={:.3f} anchor_priority={:.3f}'.format(
        index_card.get('hardness_score', 0.0),
        index_card.get('anchor_priority', 0.0)
    ))

    # v11: 瀵煎嚭typed risk semantics (濡傛灉鍚敤planner妯″紡)
    if False:
        typed_risks = export_typed_risk_semantics(distillation_seed)
        write_output(
            "typed_risk_semantics_v11.json",
            {
                'schema_version': 'typed_risk_semantics_v11',
                'risks': typed_risks,
            }
        )
        print('[v11] typed_risk_semantics_v11.json written | num_risks={}'.format(len(typed_risks)))

    # v11: 淇濆瓨dev recovery鏃ュ織
    # v11 P2-2: Write run manifest
    total_runtime_seconds = round(time.time() - _start_time, 3)
    run_manifest['total_runtime_seconds'] = total_runtime_seconds
    run_manifest['generated_files'].append('run_manifest_v11.json')
    safe_json_dump(os.path.join(run_dir, 'run_manifest_v11.json'), run_manifest)
    print(f'[TIMING] Total pipeline completed in {total_runtime_seconds:.1f}s')
    print(f'[v11] Run outputs saved to: {run_dir}')

    # v11: 鎵撳嵃妯″紡淇℃伅
    print('\n' + '='*60)
    print('v11 Mode: {}'.format('Strict Paper' if STRICT_PAPER_MODE else 'Paper'))
    if False:
        print('Planner Interface Eval: ENABLED')
    print('='*60 + '\n')


# ============================================================
# V13新增函数 (修改4-9)
# ============================================================

PL_RETENTION_RULES = {
    'primary': {
        'evidence_level': ['high'],
        'semantic_level': ['any'],  # 任何语义等级
        'description': '高证据支持，确保高质量'
    },
    'secondary': {
        'evidence_level': ['medium'],
        'semantic_level': ['high', 'medium'],
        'description': '中等证据，语义验证强'
    },
    'semantic_only': {
        'evidence_level': ['low'],
        'semantic_level': ['high'],
        'visual_level': ['high'],  # 额外要求
        'description': '低证据但语义和视觉都很强'
    }
}


def determine_pl_retention_level_rule_based(
    evidence_level: str,
    semantic_level: str,
    visual_level: str,
    judge_status: str
) -> Tuple[str, str]:
    """
    V13: 基于离散规则的保留决策

    Args:
        evidence_level: 'very_low' | 'low' | 'medium' | 'high'
        semantic_level: 'very_low' | 'low' | 'medium' | 'high'
        visual_level: 'very_low' | 'low' | 'medium' | 'high'
        judge_status: 'verified' | 'rejected'

    Returns:
        (retention_level, rejection_reason)
    """
    # 前置检查: 语义验证必须通过
    if judge_status != 'verified':
        return 'rejected', 'semantic_verification_failed'

    # Rule 1: Primary - 高证据
    if evidence_level == 'high':
        return 'primary', ''

    # Rule 2: Secondary - 中证据 + 中高语义
    elif evidence_level == 'medium':
        if semantic_level in ['high', 'medium']:
            return 'secondary', ''
        else:
            return 'rejected', 'semantic_weak_for_medium_evidence'

    # Rule 3: Semantic-only - 低证据 + 高语义 + 高视觉
    elif evidence_level == 'low':
        if semantic_level == 'high' and visual_level in ['high', 'medium']:
            return 'semantic_only', ''
        else:
            return 'rejected', 'evidence_insufficient_and_semantic_not_strong_enough'

    # Rule 4: 极低证据 - 直接拒绝
    else:  # very_low
        return 'rejected', 'evidence_extremely_low'

def assess_challenge_quality_discrete(
    confidence: str,
    evidence_count: int,
    priority_score: float,
    thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    评估挑战的质量等级（离散）
    """
    # 置信度分数
    confidence_scores = {
        'confirmed': 1.0,
        'probable': 0.75,
        'possible': 0.50,
        'weak': 0.30,
        'uncertain': 0.0
    }
    conf_score = confidence_scores.get(confidence, 0.0)

    # 证据充分性分数
    evidence_score = min(1.0, evidence_count / 3.0)

    # 综合质量分数
    quality_score = (
        0.40 * conf_score +
        0.35 * evidence_score +
        0.25 * priority_score
    )

    # 离散化
    quality_level = discretize_score_adaptive(quality_score, thresholds)

    return {
        'quality_score': round(quality_score, 4),
        'quality_level': quality_level,
        'breakdown': {
            'confidence_score': round(conf_score, 3),
            'evidence_score': round(evidence_score, 3),
            'priority_score': round(priority_score, 3)
        }
    }


def check_challenge_quality_gate(
    confidence: str,
    evidence_count: int,
    priority_score: float,
    min_confidence_threshold: float = 0.45
) -> Dict[str, Any]:
    """
    检查挑战是否通过质量门
    """
    passed = True
    details = []
    rejection_reason = ''

    # 检查1: 置信度
    if confidence not in ['confirmed', 'probable']:
        passed = False
        details.append(f"confidence={confidence}, required=['confirmed','probable']")
        rejection_reason = 'confidence_below_threshold'

    # 检查2: 证据数量
    if evidence_count < 3:
        passed = False
        details.append(f"evidence_count={evidence_count}, required>=3")
        if not rejection_reason:
            rejection_reason = 'evidence_count_insufficient'

    # 检查3: 优先级分数
    if priority_score < min_confidence_threshold:
        passed = False
        details.append(f"priority_score={priority_score:.3f}, required>={min_confidence_threshold}")
        if not rejection_reason:
            rejection_reason = 'priority_score_below_threshold'

    if passed:
        details.append("all_checks_passed")

    return {
        'passed': passed,
        'details': details,
        'rejection_reason': rejection_reason if not passed else ''
    }


def assess_challenge_risk_contribution(
    priority_score: float,
    immediacy: str
) -> str:
    """
    评估挑战对风险的贡献（离散）
    """
    immediacy_weights = {
        'immediate': 1.0,
        'near': 0.8,
        'far': 0.5,
        'global': 0.3
    }

    immediacy_weight = immediacy_weights.get(immediacy, 0.5)
    risk_contribution_score = priority_score * immediacy_weight

    if risk_contribution_score >= 0.60:
        return 'high'
    elif risk_contribution_score >= 0.35:
        return 'medium'
    else:
        return 'low'


def build_comprehensive_challenge_data(
    all_challenges: List[Dict[str, Any]],
    quality_gate_config: Dict[str, Any],
    thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    V13: 构建包含所有挑战的完整数据
    """
    comprehensive_challenges = []

    for ch in all_challenges:
        ch_type = ch.get('challenge_type', '')
        confidence = ch.get('confidence_level', 'uncertain')
        evidence_refs = ch.get('evidence_refs', [])
        evidence_count = len(evidence_refs) if isinstance(evidence_refs, list) else 0
        priority_score = float(ch.get('challenge_priority_score', 0.0))
        spatial_scope = ch.get('spatial_scope', 'unknown')
        immediacy = ch.get('immediacy', 'unknown')

        # 质量评估
        quality_assessment = assess_challenge_quality_discrete(
            confidence, evidence_count, priority_score, thresholds
        )

        # 质量门检查
        gate_check = check_challenge_quality_gate(
            confidence, evidence_count, priority_score
        )

        # 风险贡献
        risk_contribution = assess_challenge_risk_contribution(
            priority_score, immediacy
        )

        comprehensive_challenges.append({
            'challenge_id': ch.get('challenge_id', ''),
            'type': ch_type,
            'confidence': confidence,
            'evidence_count': evidence_count,
            'priority_score': round(priority_score, 4),
            'spatial_scope': spatial_scope,
            'immediacy': immediacy,

            # 质量评估
            'quality_level': quality_assessment['quality_level'],
            'quality_score': quality_assessment['quality_score'],

            # 质量门结果
            'passed_quality_gate': gate_check['passed'],
            'gate_check_details': gate_check['details'],
            'rejection_reason': gate_check['rejection_reason'],

            # 风险贡献
            'risk_contribution': risk_contribution

            # V13: 移除因果链接 - 冗余且不用于训练
        })

    # 分类
    active_challenges = [
        ch for ch in comprehensive_challenges
        if ch['passed_quality_gate']
    ]

    rejected_challenges = [
        ch for ch in comprehensive_challenges
        if not ch['passed_quality_gate']
    ]

    # 统计拒绝原因
    rejection_reasons = {}
    for ch in rejected_challenges:
        reason = ch['rejection_reason']
        rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    return {
        'all_challenges': comprehensive_challenges,
        'active_challenges': active_challenges,
        'rejected_challenges': rejected_challenges,

        'summary': {
            'total_detected': len(comprehensive_challenges),
            'passed_gate': len(active_challenges),
            'rejected': len(rejected_challenges),
            'average_quality_score': round(np.mean([
                ch['quality_score'] for ch in comprehensive_challenges
            ]), 4) if comprehensive_challenges else 0.0,
            'rejection_reasons': rejection_reasons
        }
    }


# ============================================================
# 文件太长，需要分块
# 继续在下一个文件中
# ============================================================

import numpy as np
from typing import Any, Dict, List, Tuple, Optional
try:
    from sotif_teacher_V13_modifications import (
        discretize_score_adaptive,
        THRESHOLDS_V13,
        compute_pl_risk_assessment_discrete
    )
except ModuleNotFoundError:
    # The uploaded workspace may omit this optional legacy split file.
    # Use the implementations already defined earlier in this module.
    pass
def build_comprehensive_pl_data(
    pl_packages: List[Dict[str, Any]],
    retained_pls: List[str],
    challenge_lookup: Dict[str, Dict[str, Any]],
    w1_assessment: Dict[str, Any],
    thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    V13: 构建包含所有PL候选的完整数据
    """
    comprehensive_pls = []

    for pl_pkg in pl_packages:
        pl_key = pl_pkg.get('pl_key', '')
        retained = pl_key in retained_pls

        # 提取关键信息
        verifier = pl_pkg.get('verifier_output', {})
        uncertainty = pl_pkg.get('uncertainty_output', {})

        # 计算语义分数（平均）
        activation = float(verifier.get('activation_support', 0.0))
        mechanism = float(verifier.get('mechanism_support', 0.0))
        consistency = float(verifier.get('consistency_score', 0.0))
        semantic_score = (activation + mechanism + consistency) / 3.0

        # 离散化
        evidence_level = discretize_score_adaptive(
            float(pl_pkg.get('pl_support_score', 0.0)),
            thresholds['challenge_evidence']
        )
        semantic_level = discretize_score_adaptive(
            semantic_score,
            thresholds['semantic']
        )
        visual_level = discretize_score_adaptive(
            float(verifier.get('visual_citation_evidence', 0.0)),
            thresholds['visual_citation']
        )

        # 不确定性分解（离散）
        epistemic_level = discretize_score_adaptive(
            float(uncertainty.get('ignorance_score', 0.5)),
            thresholds['challenge_evidence']  # 复用阈值
        )
        aleatoric_level = w1_assessment.get('w1_degradation_level', 'low')

        # 获取关联挑战
        linked_challenge_ids = pl_pkg.get('supported_by_challenges', [])
        linked_challenges = [
            challenge_lookup[cid] for cid in linked_challenge_ids
            if cid in challenge_lookup
        ]

        # 风险评估
        risk_assessment = compute_pl_risk_assessment_discrete(
            pl_pkg, linked_challenges, epistemic_level, thresholds['challenge_priority']
        )

        # 保留决策
        retention_level = pl_pkg.get('retention_level', 'rejected')
        rejection_reason = pl_pkg.get('rejection_reason', '')

        comprehensive_pls.append({
            'pl_key': pl_key,

            # 语义验证（离散）
            'semantic_verification': {
                'activation_level': discretize_score_adaptive(activation, thresholds['semantic']),
                'mechanism_level': discretize_score_adaptive(mechanism, thresholds['semantic']),
                'consistency_level': discretize_score_adaptive(consistency, thresholds['semantic']),
                'semantic_level': semantic_level,
                'judge_status': verifier.get('judge_status', ''),
                'passed': verifier.get('judge_status') == 'verified'
            },

            # 证据分数（离散）
            'evidence_scores': {
                'challenge_evidence_level': evidence_level,
                'visual_citation_level': visual_level,
                'semantic_level': semantic_level
            },

            # 不确定性分解（离散）
            'uncertainty': {
                'epistemic_level': epistemic_level,
                'aleatoric_level': aleatoric_level,
                'total_level': _combine_uncertainty_levels(epistemic_level, aleatoric_level)
            },

            # 风险评估
            'risk_assessment': risk_assessment,

            # 保留决策
            'retention': {
                'retained': retained,
                'retention_level': retention_level,
                'rejection_reason': rejection_reason
            },

            # 关联挑战
            'linked_challenges': linked_challenge_ids
        })

    # 分类
    active_pls = [pl for pl in comprehensive_pls if pl['retention']['retained']]

    # 统计拒绝原因
    rejection_reasons = {}
    for pl in comprehensive_pls:
        if not pl['retention']['retained']:
            reason = pl['retention']['rejection_reason']
            rejection_reasons[reason] = rejection_reasons.get(reason, 0) + 1

    return {
        'candidate_pls': comprehensive_pls,
        'active_pls': [pl['pl_key'] for pl in active_pls],

        'summary': {
            'total_candidates': len(comprehensive_pls),
            'retained': len(active_pls),
            'rejected': len(comprehensive_pls) - len(active_pls),
            'rejection_reasons': rejection_reasons
        }
    }


def _combine_uncertainty_levels(epistemic: str, aleatoric: str) -> str:
    """
    组合epistemic和aleatoric得到总不确定性等级
    """
    level_to_num = {'very_low': 0, 'low': 1, 'medium': 2, 'high': 3}
    e = level_to_num.get(epistemic, 1)
    a = level_to_num.get(aleatoric, 1)

    # 取最大值
    total_num = max(e, a)

    num_to_level = {0: 'very_low', 1: 'low', 2: 'medium', 3: 'high'}
    return num_to_level[total_num]


# ============================================================
# 修改7: 不确定性分解（已在修改6中集成）
# 这里提供独立的分解函数供其他地方使用
# ============================================================

def decompose_uncertainty_discrete(
    verifier_output: Dict[str, Any],
    pl_package: Dict[str, Any],
    w1_assessment: Dict[str, Any],
    thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    V13: 基于Evidential理论的不确定性分解（离散版本）

    Aleatoric (数据不确定性):
    - 场景固有模糊性（从W1降质）

    Epistemic (知识不确定性):
    - 证据数量不足（从challenge_evidence）

    Returns:
        {
            'epistemic_level': 'very_low' | 'low' | 'medium' | 'high',
            'aleatoric_level': 'very_low' | 'low' | 'medium' | 'high',
            'total_level': 'very_low' | 'low' | 'medium' | 'high',
            'interpretation': str,
            'uncertainty_type': str
        }
    """
    # Aleatoric: 从W1降质等级直接获取
    aleatoric_level = w1_assessment.get('w1_degradation_level', 'low')

    # Epistemic: 从证据不足程度计算
    challenge_evidence = float(pl_package.get('pl_support_score', 0.0))
    # 证据不足 = 1 - 证据充分
    epistemic_score = 1.0 - challenge_evidence
    epistemic_level = discretize_score_adaptive(epistemic_score, thresholds)

    # 总不确定性
    total_level = _combine_uncertainty_levels(epistemic_level, aleatoric_level)

    # 生成解释
    interpretation = _interpret_uncertainty_decomposition(
        aleatoric_level, epistemic_level, total_level
    )

    # 分类不确定性类型
    uncertainty_type = _classify_uncertainty_type(aleatoric_level, epistemic_level)

    return {
        'epistemic_level': epistemic_level,
        'aleatoric_level': aleatoric_level,
        'total_level': total_level,
        'interpretation': interpretation,
        'uncertainty_type': uncertainty_type
    }


def _interpret_uncertainty_decomposition(
    aleatoric: str,
    epistemic: str,
    total: str
) -> str:
    """解释不确定性分解结果"""
    if total in ['very_low', 'low']:
        return "低不确定性：场景清晰且证据充分"

    elif epistemic in ['high', 'medium'] and aleatoric in ['very_low', 'low']:
        return f"认知不确定性主导：场景清晰但证据{epistemic}，需要更多证据"

    elif aleatoric in ['high', 'medium'] and epistemic in ['very_low', 'low']:
        return f"数据不确定性主导：场景模糊性{aleatoric}，即使有更多证据也难以确定"

    elif epistemic in ['high', 'medium'] and aleatoric in ['high', 'medium']:
        return f"双高不确定性：场景模糊（{aleatoric}）且证据不足（{epistemic}）"

    else:
        return f"中等不确定性：场景模糊性{aleatoric}，证据充分性{epistemic}"


def _classify_uncertainty_type(aleatoric: str, epistemic: str) -> str:
    """分类不确定性类型"""
    return f"{epistemic}_epistemic_{aleatoric}_aleatoric"


# ============================================================
# 修改8: 拒绝推理
# 位置: sotif_teacher_V11.py 第6566行
# ============================================================

def analyze_abstention_reason(
    pl_packages: List[Dict[str, Any]],
    w1_assessment: Dict[str, Any],
    challenge_summary: Dict[str, Any]
) -> Tuple[str, str, Dict[str, Any]]:
    """
    分析拒绝的根本原因（增强版）

    Returns:
        (abstain_type, abstain_reason, decision_rationale)
    """
    # 场景特征
    has_degradation = w1_assessment.get('w1_any_degradation', False)
    significant_degradation = w1_assessment.get('w1_significant_degradation', False)
    degradation_level = w1_assessment.get('w1_degradation_level', 'very_low')
    challenges_detected = challenge_summary.get('total_detected', 0) > 0

    # PL候选情况
    num_candidates = len(pl_packages)
    semantic_passed = sum(
        1 for pkg in pl_packages
        if pkg.get('verifier_output', {}).get('judge_status') == 'verified'
    )

    # 证据情况（离散）
    evidence_levels = [
        pkg.get('evidence_scores', {}).get('challenge_evidence_level', 'very_low')
        for pkg in pl_packages
    ]
    has_high_evidence = 'high' in evidence_levels
    has_medium_evidence = 'medium' in evidence_levels

    # === 分类拒绝类型（增强逻辑）===

    # Type 1: 真正的低风险场景（严格条件）
    if not has_degradation and not challenges_detected and degradation_level == 'very_low':
        abstain_type = 'clean_scene'
        abstain_reason = 'no_trigger_hard_gate'
        rationale = {
            'scene_type': 'clean',
            'degradation_present': False,
            'degradation_level': degradation_level,
            'challenges_detected': False,
            'risk_level': 'low',
            'confidence': 'high',
            'explanation': '场景清晰，无降质，无挑战，真正的低风险'
        }

    # Type 2: 有降质但无挑战（细分）
    elif has_degradation and not challenges_detected:
        if significant_degradation:
            # 有显著降质但无挑战：可能是Teacher的TC生成问题
            abstain_type = 'degradation_without_challenges'
            abstain_reason = 'significant_degradation_no_challenges'
            rationale = {
                'scene_type': 'uncertain',
                'degradation_present': True,
                'degradation_significant': True,
                'degradation_level': degradation_level,
                'challenges_detected': False,
                'risk_level': 'uncertain',
                'explanation': '有显著降质但未生成挑战，可能需要检查TC生成逻辑'
            }
        else:
            # 轻微降质无挑战：正常的低风险
            abstain_type = 'degradation_without_challenges'
            abstain_reason = 'no_safety_critical_challenges'
            rationale = {
                'scene_type': 'low_risk_with_degradation',
                'degradation_present': True,
                'degradation_significant': False,
                'degradation_level': degradation_level,
                'challenges_detected': False,
                'risk_level': 'low',
                'explanation': '有轻微降质但未触发安全关键挑战，低风险'
            }

    # Type 3: 有挑战但语义验证未通过
    elif challenges_detected and num_candidates > 0 and semantic_passed == 0:
        abstain_type = 'semantic_verification_failed'
        abstain_reason = 'all_candidates_rejected_semantic'
        rationale = {
            'scene_type': 'uncertain',
            'degradation_present': has_degradation,
            'degradation_level': degradation_level,
            'challenges_detected': True,
            'num_challenges': challenge_summary.get('total_detected', 0),
            'candidates_proposed': num_candidates,
            'semantic_passed': 0,
            'risk_level': 'uncertain',
            'explanation': '检测到挑战但所有PL候选的语义验证未通过'
        }

    # Type 4: 语义通过但证据不足（最常见，细分）
    elif challenges_detected and semantic_passed > 0:
        if has_medium_evidence:
            # 有中等证据但不够高
            abstain_type = 'epistemic_uncertainty'
            abstain_reason = 'evidence_below_high_threshold'
            rationale = {
                'scene_type': 'medium_risk_moderate_uncertainty',
                'degradation_present': has_degradation,
                'degradation_level': degradation_level,
                'challenges_detected': True,
                'candidates_proposed': num_candidates,
                'semantic_passed': semantic_passed,
                'evidence_levels': evidence_levels,
                'risk_level': 'medium',
                'confidence': 'medium',
                'explanation': '语义验证通过且有中等证据，但未达到高置信度阈值',
                'recommended_action': 'consider_lowering_threshold_or_collect_more_evidence'
            }
        else:
            # 证据严重不足
            abstain_type = 'epistemic_uncertainty'
            abstain_reason = 'insufficient_evidence'
            rationale = {
                'scene_type': 'medium_risk_high_uncertainty',
                'degradation_present': has_degradation,
                'degradation_level': degradation_level,
                'challenges_detected': True,
                'candidates_proposed': num_candidates,
                'semantic_passed': semantic_passed,
                'evidence_levels': evidence_levels,
                'risk_level': 'medium',
                'confidence': 'low',
                'explanation': '语义验证通过但证据严重不足，高不确定性',
                'recommended_action': 'collect_more_evidence'
            }

    # Type 5: 其他情况
    else:
        abstain_type = 'quality_gate_failed'
        abstain_reason = 'quality_criteria_not_met'
        rationale = {
            'scene_type': 'uncertain',
            'degradation_present': has_degradation,
            'degradation_level': degradation_level,
            'challenges_detected': challenges_detected,
            'risk_level': 'uncertain',
            'explanation': '未通过质量门检查或其他未分类情况'
        }

    return abstain_type, abstain_reason, rationale


def compute_hypothetical_output(
    pl_packages: List[Dict[str, Any]],
    abstain_type: str
) -> Dict[str, Any]:
    """
    计算假设性输出: 如果证据充分，会输出什么?
    """
    if abstain_type == 'clean_scene':
        return {
            'would_output_pls': [],
            'explanation': '场景清晰，即使有更多证据也不会输出PL'
        }

    elif abstain_type == 'epistemic_uncertainty':
        # 找出证据等级为medium或low的PL
        candidates_near_threshold = []

        for pkg in pl_packages:
            pl_key = pkg.get('pl_key', '')
            evidence_level = pkg.get('evidence_scores', {}).get('challenge_evidence_level', 'very_low')
            semantic_passed = pkg.get('semantic_verification', {}).get('passed', False)

            if semantic_passed and evidence_level in ['medium', 'low']:
                candidates_near_threshold.append({
                    'pl_key': pl_key,
                    'current_evidence_level': evidence_level,
                    'semantic_level': pkg.get('evidence_scores', {}).get('semantic_level', 'unknown')
                })

        # 按evidence_level排序（medium > low）
        level_order = {'high': 3, 'medium': 2, 'low': 1, 'very_low': 0}
        candidates_near_threshold.sort(
            key=lambda x: level_order.get(x['current_evidence_level'], 0),
            reverse=True
        )

        return {
            'would_output_pls': [c['pl_key'] for c in candidates_near_threshold[:3]],
            'candidates_near_threshold': candidates_near_threshold,
            'explanation': '如果有更多证据支持，可能输出以下PL',
            'additional_evidence_needed': 'more_w1_evidence_or_higher_challenge_confidence'
        }

    else:
        return {
            'would_output_pls': [],
            'explanation': '无法估计假设性输出'
        }


def compute_rejection_reasoning(
    pl_packages: List[Dict[str, Any]],
    retained_pls: List[str],
    w1_assessment: Dict[str, Any],
    challenge_summary: Dict[str, Any]
) -> Dict[str, Any]:
    """
    V13: 完整的拒绝推理

    Returns:
        {
            'should_abstain': bool,
            'abstain_type': str,
            'abstain_reason': str,
            'decision_rationale': {...},
            'hypothetical_output': {...}
        }
    """
    # 决策1: 是否应该拒绝
    should_abstain = len(retained_pls) == 0

    # 决策2: 拒绝类型和原因
    if not should_abstain:
        abstain_type = 'no_abstention'
        abstain_reason = ''
        decision_rationale = {
            'sufficient_evidence': True,
            'pls_retained': len(retained_pls),
            'confidence_level': 'high'
        }
    else:
        abstain_type, abstain_reason, decision_rationale = analyze_abstention_reason(
            pl_packages, w1_assessment, challenge_summary
        )

    # 决策3: 假设性输出
    hypothetical_output = compute_hypothetical_output(pl_packages, abstain_type)

    return {
        'should_abstain': should_abstain,
        'abstain_type': abstain_type,
        'abstain_reason': abstain_reason,
        'decision_rationale': decision_rationale,
        'hypothetical_output': hypothetical_output
    }


# ============================================================
# ============================================================
# DEPRECATED: 旧的V13函数（已被新的V13模块替代）
# ============================================================
# 此函数已被以下新模块替代：
# - sotif_teacher_V13_challenge_module.py (TC生成)
# - sotif_teacher_V13_tc_pl_mapping.py (TC-PL映射)
# - sotif_teacher_V13_student_export.py (学生数据导出)
# - sotif_teacher_V13_integration.py (完整pipeline)
#
# 新架构特性：
# 1. Challenge = ISO 21448 Triggering Condition (开放式生成)
# 2. 离散置信度标签 (confirmed/probable/possible)
# 3. Self-Consistency验证 (2次采样)
# 4. TC-PL离散映射 (strong/moderate/weak/none)
# 5. 100%数据利用率 (包含拒绝样本)
#
# 保留此函数仅用于参考，不应在新代码中调用
# ============================================================

def build_student_training_data_v13_DEPRECATED(
    teacher_full: Dict[str, Any],
    distillation_seed: Dict[str, Any],
    quality_gate: Dict[str, Any],
    thresholds: Dict[str, float]
) -> Dict[str, Any]:
    """
    V13: 生成严格的Student Training Data格式

    所有连续值都离散化
    包含完整的推理链
    包含拒绝推理

    Returns:
        严格的V13格式（见student_training_strategy_v13.md）
    """
    # 提取基础信息
    frame_id = teacher_full.get('frame_id', '')
    image_url = teacher_full.get('image_url', '')
    image_path = teacher_full.get('image_path', '')

    # 检查是否为clean scene
    clean_scene = bool(distillation_seed.get('clean_scene') or teacher_full.get('clean_scene'))

    # === W1层评估 ===
    # 从trigger_status提取降质类型（已汇总）
    trigger_status = teacher_full.get('trigger_status', {})
    degradation_types = trigger_status.get('w1_degradation_types_observed', [])

    # 从scene_understanding提取详细证据
    scene_understanding = teacher_full.get('scene_understanding', {})
    w1_items = []
    for region in scene_understanding.get('ego_centric_regions', []):
        sector = region.get('sector', '')
        for deg in region.get('degradation_evidence', []):
            w1_items.append({
                'degradation_type': deg.get('type'),
                'severity': deg.get('severity'),
                'sector': sector,
                'cues': deg.get('cues', ''),
                'region_id': region.get('region_id', '')
            })

    w1_assessment = compute_w1_degradation_assessment(
        w1_items, degradation_types, thresholds['w1_severity']
    )

    # === TC层评估 ===
    # 使用trigger_conditions_full（包含完整推理链）
    all_challenges = teacher_full.get('trigger_conditions_full', [])

    # 如果trigger_conditions_full不存在，尝试coarse_challenges_full
    if not all_challenges:
        all_challenges = teacher_full.get('coarse_challenges_full', [])

    # 标准化字段名（确保兼容性）
    standardized_challenges = []
    for ch in all_challenges:
        standardized_challenges.append({
            'challenge_id': ch.get('tc_id') or ch.get('challenge_id', ''),
            'challenge_type': ch.get('trigger_condition_type') or ch.get('challenge_type', ''),
            'challenge_text': ch.get('trigger_condition_text') or ch.get('challenge_text', ''),
            'challenge_priority_score': ch.get('trigger_priority_score') or ch.get('challenge_priority_score', 0.0),
            'challenge_confidence': ch.get('trigger_confidence') or ch.get('challenge_confidence', 0.0),
            'confidence_level': ch.get('confidence_level', 'uncertain'),
            'evidence_refs': ch.get('evidence_refs', []),
            'focal_regions': ch.get('focal_regions', []),
            'spatial_scope': ch.get('spatial_scope', 'unknown'),
            'immediacy': ch.get('immediacy', 'unknown')
            # V13: 移除因果链接
        })

    challenge_data = build_comprehensive_challenge_data(
        standardized_challenges, quality_gate, thresholds['challenge_priority']
    )

    # 构建challenge_lookup
    challenge_lookup = {
        ch['challenge_id']: ch for ch in standardized_challenges
    }

    # === PL层评估 ===
    # 优先从teacher_full提取（最可靠）
    retained_pl_exports = teacher_full.get('retained_pl_exports', [])

    # 构建pl_packages：从pl_hypotheses_full提取
    pl_hypotheses_full = teacher_full.get('pl_hypotheses_full', [])

    # 如果teacher_full中没有，尝试从distillation_seed获取
    if not pl_hypotheses_full:
        pl_packages = distillation_seed.get('pl_packages', [])
        retained_pls = distillation_seed.get('retained_exports', [])
    else:
        # 从pl_hypotheses_full构建pl_packages
        pl_packages = pl_hypotheses_full
        retained_pls = [pl.get('pl_key') for pl in retained_pl_exports]

    # 确保retained_pls是字符串列表
    if retained_pls and isinstance(retained_pls[0], dict):
        retained_pls = [pl.get('pl_key') for pl in retained_pls]

    pl_data = build_comprehensive_pl_data(
        pl_packages, retained_pls, challenge_lookup,
        w1_assessment, thresholds
    )

    # === 拒绝推理 ===
    rejection_reasoning = compute_rejection_reasoning(
        pl_data['candidate_pls'],
        retained_pls,
        w1_assessment,
        challenge_data['summary']
    )

    # === 推断风险等级 ===
    risk_level = _infer_risk_level_from_data(
        pl_data, w1_assessment, challenge_data
    )

    # === 构建V13格式 ===
    v13_data = {
        'schema_version': 'student_train_v13_strict',
        'sample_id': frame_id,

        # 输入
        'input': {
            'image_path': image_path,
            'image_url': image_url
        },

        # 标签（Ground Truth）
        'labels': {
            'risk_level': risk_level,
            'active_pls': pl_data['active_pls'],
            'uncertainty': {
                'epistemic_level': _get_dominant_epistemic_level(pl_data['candidate_pls']),
                'aleatoric_level': w1_assessment.get('w1_degradation_level', 'low'),
                'total_level': _get_dominant_total_uncertainty(pl_data['candidate_pls'])
            },
            'should_abstain': rejection_reasoning['should_abstain'],
            'abstain_type': rejection_reasoning['abstain_type'],
            'label_quality': 'medium'  # 默认，需要专家标注后更新
        },

        # 推理链
        'reasoning_chain': {
            'w1_layer': {
                'degradation_level': w1_assessment.get('w1_degradation_level', 'low'),
                'degradation_types': w1_assessment.get('w1_degradation_types', []),
                'evidence_quality': w1_assessment.get('w1_evidence_quality', 'low')
            },

            'tc_layer': {
                'challenges_detected': [
                    {
                        'type': ch['type'],
                        'confidence_level': ch['confidence'],
                        'evidence_level': ch['quality_level'],
                        'passed_gate': ch['passed_quality_gate'],
                        'rejection_reason': ch['rejection_reason']
                        # 移除: 'causal_links_to_w1' - 冗余且不用于训练
                    }
                    for ch in challenge_data['all_challenges']
                ],
                'num_active_challenges': len(challenge_data['active_challenges'])
            },

            'pl_layer': {
                'candidates': [
                    {
                        'pl_key': pl['pl_key'],
                        'semantic_level': pl['evidence_scores']['semantic_level'],
                        'evidence_level': pl['evidence_scores']['challenge_evidence_level'],
                        'retained': pl['retention']['retained'],
                        'retention_level': pl['retention']['retention_level'],
                        'rejection_reason': pl['retention']['rejection_reason']
                    }
                    for pl in pl_data['candidate_pls']
                ],
                'num_retained': len(pl_data['active_pls'])
            }
        },

        # 拒绝推理
        'rejection_reasoning': rejection_reasoning,

        # 元数据
        'metadata': {
            'curriculum_stage': _assign_curriculum_stage(risk_level, len(pl_data['active_pls'])),
            'difficulty': _assess_difficulty(w1_assessment, len(pl_data['candidate_pls'])),
            'sample_weight': 1.0,  # 默认权重
            'use_for_contrastive': len(pl_data['candidate_pls']) > 0 and len(pl_data['active_pls']) == 0
        }
    }

    # === 数据一致性验证 ===
    validation_errors = validate_v13_consistency(teacher_full, v13_data)

    if validation_errors:
        # 记录警告但不阻止生成
        print(f"[WARNING] V13 validation errors for {frame_id}:")
        for error in validation_errors:
            print(f"  - {error}")

        # 添加验证状态到元数据
        v13_data['metadata']['validation_status'] = 'warning'
        v13_data['metadata']['validation_errors'] = validation_errors
    else:
        v13_data['metadata']['validation_status'] = 'passed'

    return v13_data


def _infer_risk_level_from_data(
    pl_data: Dict[str, Any],
    w1_assessment: Dict[str, Any],
    challenge_data: Dict[str, Any]
) -> str:
    """
    从数据推断风险等级
    """
    # 如果有保留的PL，根据PL的风险等级判断
    if pl_data['active_pls']:
        risk_levels = [
            pl['risk_assessment']['risk_level']
            for pl in pl_data['candidate_pls']
            if pl['retention']['retained']
        ]
        # 取最高风险
        if 'high' in risk_levels:
            return 'high'
        elif 'medium' in risk_levels:
            return 'medium'
        else:
            return 'low'

    # 如果没有保留PL，根据W1和TC判断
    else:
        w1_level = w1_assessment.get('w1_degradation_level', 'low')
        has_challenges = challenge_data['summary']['total_detected'] > 0

        if w1_level in ['high', 'medium'] and has_challenges:
            return 'medium'  # 有降质和挑战，但证据不足
        else:
            return 'low'


def _get_dominant_epistemic_level(candidate_pls: List[Dict[str, Any]]) -> str:
    """获取主导的epistemic等级"""
    if not candidate_pls:
        return 'low'

    levels = [pl['uncertainty']['epistemic_level'] for pl in candidate_pls]
    # 取最高等级
    if 'high' in levels:
        return 'high'
    elif 'medium' in levels:
        return 'medium'
    elif 'low' in levels:
        return 'low'
    else:
        return 'very_low'


def _get_dominant_total_uncertainty(candidate_pls: List[Dict[str, Any]]) -> str:
    """获取主导的总不确定性等级"""
    if not candidate_pls:
        return 'low'

    levels = [pl['uncertainty']['total_level'] for pl in candidate_pls]
    # 取最高等级
    if 'high' in levels:
        return 'high'
    elif 'medium' in levels:
        return 'medium'
    elif 'low' in levels:
        return 'low'
    else:
        return 'very_low'


def _assign_curriculum_stage(risk_level: str, num_retained_pls: int) -> int:
    """
    分配课程学习阶段

    Stage 1: 简单案例（清晰的高风险 vs 低风险）
    Stage 2: 边界案例（部分PL被拒绝）
    Stage 3: 困难案例（所有PL被拒绝）
    """
    if num_retained_pls >= 2:
        return 1  # 简单案例
    elif num_retained_pls == 1:
        return 2  # 边界案例
    else:
        if risk_level == 'low':
            return 1  # 真正的低风险，简单案例
        else:
            return 3  # 证据不足的中风险，困难案例


def _assess_difficulty(w1_assessment: Dict[str, Any], num_candidates: int) -> str:
    """
    评估样本难度
    """
    w1_level = w1_assessment.get('w1_degradation_level', 'low')

    if w1_level in ['high', 'medium'] and num_candidates >= 3:
        return 'hard'
    elif w1_level == 'low' and num_candidates == 0:
        return 'easy'
    else:
        return 'medium'


def validate_v13_consistency(
    teacher_full: Dict[str, Any],
    v13_data: Dict[str, Any]
) -> List[str]:
    """
    验证V13数据与Teacher输出的一致性

    Returns:
        错误列表（空列表表示通过）
    """
    errors = []

    # 检查1: PL数量一致性
    teacher_pls = len(teacher_full.get('retained_pl_exports', []))
    v13_pls = len(v13_data.get('labels', {}).get('active_pls', []))
    if teacher_pls != v13_pls:
        errors.append(
            f'PL count mismatch: Teacher={teacher_pls}, V13={v13_pls}'
        )

    # 检查2: Clean scene一致性
    teacher_clean = teacher_full.get('clean_scene', False)
    v13_abstain_type = v13_data.get('labels', {}).get('abstain_type', '')
    v13_clean = (v13_abstain_type == 'clean_scene')

    # 如果Teacher说不是clean，V13不应该标记为clean_scene
    if not teacher_clean and v13_clean:
        errors.append(
            f'Clean scene mismatch: Teacher=False, V13=clean_scene'
        )

    # 检查3: 降质检测一致性
    trigger_status = teacher_full.get('trigger_status', {})
    teacher_has_deg = trigger_status.get('scene_has_degradation', False)

    w1_layer = v13_data.get('reasoning_chain', {}).get('w1_layer', {})
    v13_deg_level = w1_layer.get('degradation_level', 'very_low')
    v13_deg_types = w1_layer.get('degradation_types', [])
    v13_has_deg = (v13_deg_level not in ['very_low']) or (len(v13_deg_types) > 0)

    if teacher_has_deg and not v13_has_deg:
        errors.append(
            f'Degradation mismatch: Teacher has degradation, V13 shows none'
        )

    # 检查4: 挑战检测一致性
    teacher_challenges = len(teacher_full.get('trigger_conditions_full', []))
    if teacher_challenges == 0:
        teacher_challenges = len(teacher_full.get('coarse_challenges_full', []))

    tc_layer = v13_data.get('reasoning_chain', {}).get('tc_layer', {})
    v13_challenges = len(tc_layer.get('challenges_detected', []))

    if teacher_challenges > 0 and v13_challenges == 0:
        errors.append(
            f'Challenge mismatch: Teacher={teacher_challenges}, V13=0'
        )

    return errors




# ============================================================
# V13新增函数 (修改4-9)
# ============================================================


if __name__ == "__main__":
    main()
