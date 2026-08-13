import os
import sys
import requests
from dotenv import load_dotenv


# ============================================================
# MODEL EVALUATOR — CANDIDATE RANKER
# ============================================================
#
# PRE-TESTING ONLY
#
# This script:
#   1. Loads public OpenRouter catalog.
#   2. Loads account-filtered catalog.
#   3. Filters technically compatible models.
#   4. Checks account availability / policy.
#   5. Checks benchmark compatibility.
#   6. Groups eligible models by price.
#   7. Selects primary benchmark models.
#   8. Builds runtime reserve pools.
#   9. Checks benchmark budget.
#
# IMPORTANT:
# This script NEVER sends Chat Completion requests.
#
# No:
#   POST /api/v1/chat/completions
#
# Therefore:
#   - no LLM generation
#   - no benchmark spending
#   - no retries
#
# Runtime 429/404/5xx errors are handled later
# by the benchmark runner, NOT by this ranker.
# ============================================================


# ============================================================
# CONFIG
# ============================================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")

BASE_URL = "https://openrouter.ai/api/v1"

PUBLIC_MODELS_URL = f"{BASE_URL}/models"
USER_MODELS_URL = f"{BASE_URL}/models/user"

REQUEST_TIMEOUT = 20

SAFETY_BUDGET = 1.00

ESTIMATED_INPUT_TOKENS = 250
MAX_OUTPUT_TOKENS = 150


# ============================================================
# PRIMARY BENCHMARK DISTRIBUTION
# ============================================================

PRIMARY_COUNTS = {
    "FREE": 2,
    "VERY CHEAP": 1,
    "CHEAP": 1,
    "MID": 1,
    "PREMIUM": 1,
}


# ============================================================
# RESERVE POOL SIZE
# ============================================================

RESERVE_COUNTS = {
    "FREE": 8,
    "VERY CHEAP": 5,
    "CHEAP": 5,
    "MID": 3,
    "PREMIUM": 3,
}


CATEGORY_ORDER = [
    "FREE",
    "VERY CHEAP",
    "CHEAP",
    "MID",
    "PREMIUM",
]


# ============================================================
# HEADERS
# ============================================================

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "HTTP-Referer": "https://openrouter.ai/",
    "X-Title": "Model Evaluator",
}


# ============================================================
# HTTP
# ============================================================

def get_json(url):
    response = requests.get(
        url,
        headers=HEADERS,
        timeout=REQUEST_TIMEOUT,
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# PRICING
# ============================================================

def get_prices(model):
    pricing = model.get("pricing") or {}

    try:
        prompt_price = float(
            pricing.get("prompt", 0) or 0
        )

        completion_price = float(
            pricing.get("completion", 0) or 0
        )

        request_price = float(
            pricing.get("request", 0) or 0
        )

    except (TypeError, ValueError):
        return None, None, None

    return (
        prompt_price,
        completion_price,
        request_price,
    )


def valid_prices(
    prompt_price,
    completion_price,
    request_price,
):
    if prompt_price is None:
        return False

    if completion_price is None:
        return False

    if request_price is None:
        return False

    if prompt_price < 0:
        return False

    if completion_price < 0:
        return False

    if request_price < 0:
        return False

    return True


# ============================================================
# PRICE CATEGORY
# ============================================================

def price_category(
    prompt_price,
    completion_price,
    request_price,
):
    if (
        prompt_price == 0
        and completion_price == 0
        and request_price == 0
    ):
        return "FREE"

    signal = (
        (prompt_price + completion_price) / 2
        + request_price
    )

    if signal <= 0.0000002:
        return "VERY CHEAP"

    if signal <= 0.000002:
        return "CHEAP"

    if signal <= 0.00001:
        return "MID"

    return "PREMIUM"


# ============================================================
# TECHNICAL MODALITY CHECK
# ============================================================

def is_text_to_text(model):
    architecture = (
        model.get("architecture")
        or {}
    )

    inputs = (
        architecture.get(
            "input_modalities",
            [],
        )
        or []
    )

    outputs = (
        architecture.get(
            "output_modalities",
            [],
        )
        or []
    )

    return (
        "text" in inputs
        and "text" in outputs
    )


# ============================================================
# BENCHMARK-SPECIFIC SPECIALIZATION CHECK
# ============================================================
#
# Our benchmark is:
#
#     creative text generation
#     "Weather song generation"
#
# Therefore we do NOT want models whose primary purpose
# is audio/music/image/video/embedding/reranking/etc.
#
# IMPORTANT:
# We DO NOT reject models simply because they support coding.
# A general-purpose LLM with coding capabilities is still
# valid for this benchmark.
# ============================================================

def is_specialized(model):

    model_id = str(
        model.get("id", "")
    ).strip().lower()

    name = str(
        model.get("name", "")
    ).strip().lower()

    description = str(
        model.get("description", "")
    ).strip().lower()

    text = (
        f"{model_id} "
        f"{name} "
        f"{description}"
    )

    # --------------------------------------------------------
    # Explicit model-family exclusions
    # --------------------------------------------------------
    #
    # These are specialized model families that should never
    # become candidates for our text-song benchmark.
    #

    specialized_id_patterns = [
        # Music / audio
        "lyria",
        "musicgen",
        "music-generation",
        "music_generator",
        "audio-generation",
        "audio_generator",
        "text-to-music",
        "text2music",

        # Speech
        "whisper",
        "parakeet",
        "speech-to-text",
        "speech_to_text",
        "text-to-speech",
        "text_to_speech",
        "tts",

        # Image generation
        "flux",
        "stable-diffusion",
        "stable_diffusion",
        "sdxl",
        "sd3",
        "imagen",
        "seedream",

        # Video generation
        "seedance",
        "veo",
        "wan-video",
        "text-to-video",
        "text_to_video",

        # Embeddings / reranking
        "embedding",
        "embeddings",
        "reranker",
        "rerank",

        # Infrastructure router
        "openrouter/free",
    ]

    for pattern in specialized_id_patterns:
        if pattern in model_id:
            return True

    # --------------------------------------------------------
    # Description / name based exclusions
    # --------------------------------------------------------

    excluded_phrases = [
        # Audio
        "music generation",
        "music generator",
        "audio generation",
        "audio generator",
        "text-to-music",
        "text to music",
        "speech-to-text",
        "speech to text",
        "text-to-speech",
        "text to speech",
        "speech synthesis",
        "voice generation",

        # Image
        "image generation",
        "image generator",
        "text-to-image",
        "text to image",
        "image editing",
        "image editor",
        "image generation model",

        # Video
        "video generation",
        "video generator",
        "text-to-video",
        "text to video",
        "video generation model",

        # Embeddings / ranking
        "embedding model",
        "embedding model",
        "reranker",
        "reranking model",
        "ranking model",

        # Moderation / classification
        "moderation model",
        "content moderation",

        # OCR / extraction
        "ocr model",
        "optical character recognition",
    ]

    for phrase in excluded_phrases:
        if phrase in text:
            return True

    return False


# ============================================================
# BENCHMARK COMPATIBILITY
# ============================================================

def benchmark_compatibility(model):

    architecture = (
        model.get("architecture")
        or {}
    )

    inputs = (
        architecture.get(
            "input_modalities",
            [],
        )
        or []
    )

    outputs = (
        architecture.get(
            "output_modalities",
            [],
        )
        or []
    )

    if "text" not in inputs:
        return (
            False,
            "Model does not accept text input.",
        )

    if "text" not in outputs:
        return (
            False,
            "Model does not produce text output.",
        )

    context = int(
        model.get(
            "context_length",
            0,
        )
        or 0
    )

    if context < 1000:
        return (
            False,
            "Context window is too small.",
        )

    return (
        True,
        "Catalog metadata is compatible with the creative text-generation benchmark.",
    )


# ============================================================
# REASONING SUPPORT
# ============================================================

def reasoning_supported(model):

    parameters = (
        model.get(
            "supported_parameters",
            [],
        )
        or []
    )

    return (
        "reasoning" in parameters
        or "reasoning_effort" in parameters
        or "include_reasoning" in parameters
    )


# ============================================================
# ACCOUNT MODELS
# ============================================================

def make_user_model_map(user_models):

    result = {}

    for model in user_models:

        model_id = model.get("id")

        if model_id:
            result[model_id] = model

    return result


# ============================================================
# REQUEST COST
# ============================================================

def estimated_cost(model):

    return (
        ESTIMATED_INPUT_TOKENS
        * model["prompt_price"]
        +
        MAX_OUTPUT_TOKENS
        * model["completion_price"]
        +
        model["request_price"]
    )


# ============================================================
# METADATA SCORE
# ============================================================

def metadata_score(model):

    score = 0

    context = model["context"]
    parameters = model["supported_parameters"]

    if context >= 8000:
        score += 15

    if context >= 32000:
        score += 5

    if context >= 128000:
        score += 5

    if "max_tokens" in parameters:
        score += 10

    if "temperature" in parameters:
        score += 10

    if "response_format" in parameters:
        score += 3

    if model["description"]:
        score += 2

    if model["benchmark_compatible"]:
        score += 10

    if model["available"]:
        score += 15

    if model["eligible"]:
        score += 15

    return min(score, 100)


# ============================================================
# NORMALIZE MODEL
# ============================================================

def normalize_model(
    model,
    user_model,
):

    (
        prompt_price,
        completion_price,
        request_price,
    ) = get_prices(model)

    if not valid_prices(
        prompt_price,
        completion_price,
        request_price,
    ):
        return None

    compatible, compatibility_reason = (
        benchmark_compatibility(model)
    )

    available = (
        user_model is not None
    )

    if available:

        policy_status = (
            "ACCOUNT_POLICY_ALLOWED"
        )

        policy_reason = (
            "Model is present in the account-filtered "
            "OpenRouter catalog."
        )

    else:

        policy_status = "BLOCKED"

        policy_reason = (
            "Model exists globally but is not available "
            "under the current account policy."
        )

    result = {

        "id": model.get(
            "id",
            "",
        ),

        "name": model.get(
            "name",
            model.get(
                "id",
                "",
            ),
        ),

        "description": model.get(
            "description",
            "",
        ),

        "category": price_category(
            prompt_price,
            completion_price,
            request_price,
        ),

        "prompt_price": prompt_price,

        "completion_price": completion_price,

        "request_price": request_price,

        "context": int(
            model.get(
                "context_length",
                0,
            )
            or 0
        ),

        "supported_parameters": (
            model.get(
                "supported_parameters",
                [],
            )
            or []
        ),

        "available": available,

        "policy_status": policy_status,

        "policy_reason": policy_reason,

        "benchmark_compatible": compatible,

        "benchmark_compatibility_reason":
            compatibility_reason,

        "eligible": (
            available
            and compatible
        ),

        "reasoning_supported":
            reasoning_supported(model),
    }

    result["estimated_request_cost"] = (
        estimated_cost(result)
    )

    result["metadata_score"] = (
        metadata_score(result)
    )

    return result


# ============================================================
# SORTING
# ============================================================

def sort_models(models):

    return sorted(
        models,
        key=lambda model: (
            -model["metadata_score"],
            model["estimated_request_cost"],
            -model["context"],
            model["id"],
        ),
    )


# ============================================================
# PRIMARY + RESERVE
# ============================================================

def build_shortlist(categories):

    primary = []

    reserves = {}

    selected_ids = set()

    for category in CATEGORY_ORDER:

        models = sort_models(
            categories.get(
                category,
                [],
            )
        )

        primary_count = (
            PRIMARY_COUNTS[
                category
            ]
        )

        reserve_count = (
            RESERVE_COUNTS[
                category
            ]
        )

        primary_models = models[
            :primary_count
        ]

        for model in primary_models:

            if model["id"] in selected_ids:
                continue

            primary.append(model)

            selected_ids.add(
                model["id"]
            )

        reserve_models = []

        remaining = models[
            primary_count:
            primary_count + reserve_count
        ]

        for model in remaining:

            if model["id"] in selected_ids:
                continue

            reserve_models.append(model)

        reserves[category] = reserve_models

    return primary, reserves


# ============================================================
# MAIN
# ============================================================

def run_candidate_ranking():

    if not API_KEY:

        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured."
        )

    print()
    print("=" * 75)
    print("MODEL EVALUATOR — CANDIDATE RANKING")
    print("=" * 75)

    # ========================================================
    # PUBLIC CATALOG
    # ========================================================

    print()
    print(
        "Loading OpenRouter public model catalog..."
    )

    public_data = get_json(
        PUBLIC_MODELS_URL
    )

    all_models = public_data.get(
        "data",
        [],
    )

    print(
        f"All models from OpenRouter: "
        f"{len(all_models)}"
    )

    # ========================================================
    # ACCOUNT CATALOG
    # ========================================================

    print()
    print(
        "Loading account-filtered model catalog..."
    )

    user_data = get_json(
        USER_MODELS_URL
    )

    user_models = user_data.get(
        "data",
        [],
    )

    user_model_map = (
        make_user_model_map(
            user_models
        )
    )

    print(
        "Models available under current account policy: "
        f"{len(user_models)}"
    )

    # ========================================================
    # TECHNICAL FILTERING
    # ========================================================

    technical_candidates = []

    rejected_invalid_pricing = 0
    rejected_modality = 0
    rejected_specialized = 0

    for model in all_models:

        prices = get_prices(model)

        if not valid_prices(*prices):

            rejected_invalid_pricing += 1
            continue

        if not is_text_to_text(model):

            rejected_modality += 1
            continue

        if is_specialized(model):

            rejected_specialized += 1
            continue

        normalized = normalize_model(
            model,
            user_model_map.get(
                model.get("id")
            ),
        )

        if normalized is None:

            rejected_invalid_pricing += 1
            continue

        technical_candidates.append(
            normalized
        )

    # ========================================================
    # ACCOUNT POLICY + BENCHMARK COMPATIBILITY
    # ========================================================

    eligible_models = []

    rejected_policy = 0
    rejected_compatibility = 0

    for model in technical_candidates:

        if not model["available"]:

            rejected_policy += 1
            continue

        if not model["benchmark_compatible"]:

            rejected_compatibility += 1
            continue

        model["eligible"] = True

        model["metadata_score"] = (
            metadata_score(model)
        )

        eligible_models.append(
            model
        )

    # ========================================================
    # CATEGORIES
    # ========================================================

    categories = {
        "FREE": [],
        "VERY CHEAP": [],
        "CHEAP": [],
        "MID": [],
        "PREMIUM": [],
    }

    for model in eligible_models:

        categories[
            model["category"]
        ].append(model)

    for category in CATEGORY_ORDER:

        categories[
            category
        ] = sort_models(
            categories[
                category
            ]
        )

    # ========================================================
    # PRIMARY + RESERVES
    # ========================================================

    (
        primary_models,
        reserve_pools,
    ) = build_shortlist(
        categories
    )

    # ========================================================
    # BUDGET
    # ========================================================

    estimated_max_cost = sum(
        model[
            "estimated_request_cost"
        ]
        for model in primary_models
    )

    remaining_budget = (
        SAFETY_BUDGET
        - estimated_max_cost
    )

    budget_ok = (
        estimated_max_cost
        <= SAFETY_BUDGET
    )

    # ========================================================
    # FILTERING RESULTS
    # ========================================================

    print()
    print("=" * 75)
    print("FILTERING RESULTS")
    print("=" * 75)

    print(
        f"Technical candidates: "
        f"{len(technical_candidates)}"
    )

    print(
        "Eligible under account policy + "
        f"benchmark compatibility: "
        f"{len(eligible_models)}"
    )

    print(
        f"Rejected by account policy: "
        f"{rejected_policy}"
    )

    print(
        f"Rejected benchmark compatibility: "
        f"{rejected_compatibility}"
    )

    print(
        f"Rejected invalid pricing: "
        f"{rejected_invalid_pricing}"
    )

    print(
        f"Rejected modality: "
        f"{rejected_modality}"
    )

    print(
        f"Rejected specialized: "
        f"{rejected_specialized}"
    )

    # ========================================================
    # CATEGORY STATISTICS
    # ========================================================

    print()
    print("=" * 75)
    print("ELIGIBLE CATEGORY STATISTICS")
    print("=" * 75)

    for category in CATEGORY_ORDER:

        print(
            f"{category:12} : "
            f"{len(categories[category])} models"
        )

    # ========================================================
    # PRIMARY SHORTLIST
    # ========================================================

    print()
    print("=" * 75)
    print("PRIMARY BENCHMARK SHORTLIST")
    print("=" * 75)

    for index, model in enumerate(
        primary_models,
        start=1,
    ):

        print()

        print(
            f"{index}. "
            f"{model['id']}"
        )

        print(
            f"   Name: "
            f"{model['name']}"
        )

        print(
            f"   Category: "
            f"{model['category']}"
        )

        print(
            f"   Available: "
            f"{model['available']}"
        )

        print(
            f"   Data policy: "
            f"{model['policy_status']}"
        )

        print(
            f"   Benchmark compatible: "
            f"{model['benchmark_compatible']}"
        )

        print(
            f"   Compatibility: "
            f"{model['benchmark_compatibility_reason']}"
        )

        print(
            f"   Reasoning supported: "
            f"{model['reasoning_supported']}"
        )

        print(
            f"   Context: "
            f"{model['context']}"
        )

        print(
            f"   Input price: "
            f"${model['prompt_price']}"
        )

        print(
            f"   Output price: "
            f"${model['completion_price']}"
        )

        print(
            f"   Request price: "
            f"${model['request_price']}"
        )

        print(
            f"   Metadata score: "
            f"{model['metadata_score']}"
        )

        print(
            f"   Estimated request cost: "
            f"${model['estimated_request_cost']:.8f}"
        )

    # ========================================================
    # RESERVE POOLS
    # ========================================================

    print()
    print("=" * 75)
    print("RUNTIME RESERVE POOLS")
    print("=" * 75)

    for category in CATEGORY_ORDER:

        reserve_models = (
            reserve_pools.get(
                category,
                [],
            )
        )

        print()

        print(
            f"{category}: "
            f"{len(reserve_models)} reserve model(s)"
        )

        for index, model in enumerate(
            reserve_models,
            start=1,
        ):

            print(
                f"  {index}. "
                f"{model['id']} "
                f"(score="
                f"{model['metadata_score']}, "
                f"estimated="
                f"${model['estimated_request_cost']:.8f})"
            )

    # ========================================================
    # BUDGET CHECK
    # ========================================================

    print()
    print("=" * 75)
    print("BENCHMARK BUDGET CHECK")
    print("=" * 75)

    print(
        f"Models selected: "
        f"{len(primary_models)}"
    )

    print(
        f"Estimated input tokens/model: "
        f"{ESTIMATED_INPUT_TOKENS}"
    )

    print(
        f"Maximum output tokens/model: "
        f"{MAX_OUTPUT_TOKENS}"
    )

    print(
        f"Estimated maximum cost: "
        f"${estimated_max_cost:.8f}"
    )

    print(
        f"Safety budget: "
        f"${SAFETY_BUDGET:.2f}"
    )

    if budget_ok:

        print(
            "STATUS: OK — benchmark is within safety budget."
        )

        print(
            f"Estimated remaining safety budget: "
            f"${remaining_budget:.8f}"
        )

    else:

        print(
            "STATUS: BLOCKED — benchmark exceeds safety budget."
        )

    # ========================================================
    # RUNTIME INFORMATION
    # ========================================================

    print()
    print("=" * 75)
    print("RUNTIME AVAILABILITY NOTE")
    print("=" * 75)

    print(
        "Catalog eligibility does NOT guarantee runtime "
        "provider availability."
    )

    print(
        "A real benchmark request can still return "
        "HTTP 429, HTTP 404, HTTP 5xx or empty content."
    )

    print(
        "Runtime failures are handled by the benchmark "
        "runner, not by candidate_ranker.py."
    )

    print(
        "Reserve models are NOT called automatically."
    )

    print(
        "No retry loop is performed."
    )

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    free_primary_count = len(
        [
            model
            for model in primary_models
            if model["category"] == "FREE"
        ]
    )

    free_reserve_count = len(
        reserve_pools.get(
            "FREE",
            [],
        )
    )

    print()
    print("=" * 75)

    print(
        f"Models selected for benchmark: "
        f"{len(primary_models)}"
    )

    print(
        f"FREE primary models: "
        f"{free_primary_count}"
    )

    print(
        f"FREE reserve models: "
        f"{free_reserve_count}"
    )

    print()

    print(
        "CATALOG / ACCOUNT POLICY / "
        "COMPATIBILITY CHECKS ONLY."
    )

    print(
        "NO CHAT COMPLETION REQUESTS WERE SENT."
    )

    print(
        "NO BENCHMARK MONEY WAS SPENT."
    )

    print("=" * 75)

    # ========================================================
    # RETURN DATA FOR STREAMLIT
    # ========================================================

    return {
        "all_models": all_models,

        "user_models": user_models,

        "technical_candidates":
            technical_candidates,

        "eligible_models":
            eligible_models,

        "categories":
            categories,

        "primary_models":
            primary_models,

        "benchmark_shortlist":
            primary_models,

        "reserve_pools":
            reserve_pools,

        "estimated_max_cost":
            estimated_max_cost,

        "safety_budget":
            SAFETY_BUDGET,

        "remaining_budget":
            remaining_budget,

        "budget_ok":
            budget_ok,

        "stats": {
            "all_models":
                len(all_models),

            "account_models":
                len(user_models),

            "technical_candidates":
                len(technical_candidates),

            "eligible_models":
                len(eligible_models),

            "rejected_policy":
                rejected_policy,

            "rejected_compatibility":
                rejected_compatibility,

            "rejected_invalid_pricing":
                rejected_invalid_pricing,

            "rejected_modality":
                rejected_modality,

            "rejected_specialized":
                rejected_specialized,
        },
    }


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        run_candidate_ranking()

    except requests.RequestException as error:

        print()
        print("=" * 75)
        print("OPENROUTER REQUEST ERROR")
        print("=" * 75)

        print(error)

        print()

        print(
            "The OpenRouter catalog could not be loaded."
        )

        sys.exit(1)

    except Exception as error:

        print()
        print("=" * 75)
        print("CANDIDATE RANKER ERROR")
        print("=" * 75)

        print(
            f"{type(error).__name__}: "
            f"{error}"
        )

        sys.exit(1)