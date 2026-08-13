import os
import time

import requests
from dotenv import load_dotenv


# ============================================================
# MODEL EVALUATOR — RUNTIME AVAILABILITY CHECK
# ============================================================
#
# PURPOSE
# -------
# This module performs the FINAL runtime qualification step
# before a model is allowed into the real benchmark.
#
# Pipeline:
#
#     candidate_ranker.py
#             |
#             v
#       selected models
#             |
#             v
#     availability_check.py
#             |
#       real API request
#             |
#        +----+----+
#        |         |
#      success   failure
#        |         |
#        v         X
#     qualified   discard
#        |
#        v
#     benchmark.py
#
# IMPORTANT
# ---------
# A model existing in /models/user does NOT guarantee that
# the model can successfully process a real request right now.
#
# Therefore:
#
#     account availability
#             !=
#     runtime availability
#
# This module closes that gap.
#
# FAILED MODELS ARE NOT RETURNED AS QUALIFIED MODELS.
#
# This module does NOT perform the actual benchmark.
# The qualification request is intentionally tiny.
# ============================================================


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv(
    "OPENROUTER_API_KEY"
)

BASE_URL = (
    "https://openrouter.ai/api/v1"
)

MODELS_URL = (
    f"{BASE_URL}/models"
)

USER_MODELS_URL = (
    f"{BASE_URL}/models/user"
)

CHAT_COMPLETIONS_URL = (
    f"{BASE_URL}/chat/completions"
)


# Catalog requests.
CATALOG_TIMEOUT = 20


# Runtime qualification request.
#
# This is deliberately short because this is NOT the
# benchmark request.
RUNTIME_TIMEOUT = 30

RUNTIME_MAX_TOKENS = 5

RUNTIME_TEMPERATURE = 0


# ============================================================
# HEADERS
# ============================================================

def get_headers():
    """
    Headers used for all OpenRouter requests.
    """

    if not API_KEY:

        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured."
        )

    return {
        "Authorization":
            f"Bearer {API_KEY}",

        "Content-Type":
            "application/json",

        "HTTP-Referer":
            "http://localhost:8501",

        "X-Title":
            "Model Evaluator",
    }


# ============================================================
# GET JSON
# ============================================================

def get_json(url):
    """
    Perform a GET request and return JSON.
    """

    response = requests.get(
        url,
        headers=get_headers(),
        timeout=CATALOG_TIMEOUT,
    )

    response.raise_for_status()

    return response.json()


# ============================================================
# PUBLIC CATALOG
# ============================================================

def get_all_models():
    """
    Return the public OpenRouter model catalog.
    """

    data = get_json(
        MODELS_URL
    )

    return data.get(
        "data",
        [],
    ) or []


# ============================================================
# ACCOUNT CATALOG
# ============================================================

def get_user_models():
    """
    Return models available under the current account policy.

    This reflects the account's provider/privacy/guardrail
    configuration.

    IMPORTANT:
    This is still only a catalog-level check.
    It does NOT prove runtime availability.
    """

    data = get_json(
        USER_MODELS_URL
    )

    return data.get(
        "data",
        [],
    ) or []


# ============================================================
# MODEL LOOKUP
# ============================================================

def build_model_lookup(models):
    """
    Convert a model list into:

        model_id -> model object
    """

    return {
        model.get("id"): model
        for model in models
        if model.get("id")
    }


# ============================================================
# CATALOG AVAILABILITY
# ============================================================

def check_model_availability(
    model_id,
    public_lookup,
    user_lookup,
):
    """
    Check whether the model exists globally and is allowed
    under the current account policy.

    NO completion request is sent here.
    """

    public_model = public_lookup.get(
        model_id
    )

    user_model = user_lookup.get(
        model_id
    )

    # --------------------------------------------------------
    # Not found globally
    # --------------------------------------------------------

    if public_model is None:

        return {
            "model": model_id,
            "exists": False,
            "available_for_account": False,
            "eligible": False,
            "policy_status": "NOT_FOUND",
            "reason": (
                "Model does not exist in "
                "the public catalog."
            ),
        }

    # --------------------------------------------------------
    # Exists but blocked for account
    # --------------------------------------------------------

    if user_model is None:

        return {
            "model": model_id,
            "exists": True,
            "available_for_account": False,
            "eligible": False,
            "policy_status": "BLOCKED",
            "reason": (
                "Model is not available "
                "under the current account policy."
            ),
        }

    # --------------------------------------------------------
    # Catalog allowed
    # --------------------------------------------------------

    return {
        "model": model_id,
        "exists": True,
        "available_for_account": True,
        "eligible": True,
        "policy_status": (
            "ACCOUNT_POLICY_ALLOWED"
        ),
        "reason": (
            "Model is available under "
            "the current account policy."
        ),
    }


# ============================================================
# RESPONSE TEXT EXTRACTION
# ============================================================

def extract_response_text(data):
    """
    Extract usable text from an OpenRouter completion response.

    Supports:

        message.content -> string

        message.content -> list of parts

        choice.text -> fallback
    """

    choices = data.get(
        "choices",
        [],
    ) or []

    if not choices:
        return ""

    choice = choices[0] or {}

    message = (
        choice.get("message")
        or {}
    )

    content = message.get(
        "content"
    )

    # --------------------------------------------------------
    # String content
    # --------------------------------------------------------

    if isinstance(
        content,
        str,
    ):

        return content.strip()

    # --------------------------------------------------------
    # Structured content
    # --------------------------------------------------------

    if isinstance(
        content,
        list,
    ):

        parts = []

        for item in content:

            if isinstance(
                item,
                str,
            ):

                if item.strip():
                    parts.append(
                        item.strip()
                    )

            elif isinstance(
                item,
                dict,
            ):

                text = item.get(
                    "text"
                )

                if isinstance(
                    text,
                    str,
                ):

                    if text.strip():
                        parts.append(
                            text.strip()
                        )

        return "\n".join(
            parts
        ).strip()

    # --------------------------------------------------------
    # Legacy fallback
    # --------------------------------------------------------

    fallback = choice.get(
        "text"
    )

    if isinstance(
        fallback,
        str,
    ):

        return fallback.strip()

    return ""


# ============================================================
# RUNTIME QUALIFICATION REQUEST
# ============================================================

def runtime_check_model(
    model_id,
):
    """
    Send ONE minimal real Chat Completion request.

    The model is qualified only when:

        HTTP status is successful
        AND
        response contains usable generated content.

    No retries are performed.

    A failure simply means:
        this model is NOT qualified.

    The detailed failure is returned internally so the caller
    can log/debug it if needed, but failed models are never
    included in the qualified list.
    """

    payload = {
        "model": model_id,

        "messages": [
            {
                "role": "user",
                "content": (
                    "Reply with exactly: OK"
                ),
            }
        ],

        "max_tokens":
            RUNTIME_MAX_TOKENS,

        "temperature":
            RUNTIME_TEMPERATURE,

        "provider": {
            "allow_fallbacks": True,
        },
    }

    started = time.perf_counter()

    try:

        response = requests.post(
            CHAT_COMPLETIONS_URL,
            headers=get_headers(),
            json=payload,
            timeout=RUNTIME_TIMEOUT,
        )

        elapsed = (
            time.perf_counter()
            - started
        )

        # ----------------------------------------------------
        # HTTP failure
        # ----------------------------------------------------

        if not response.ok:

            return {
                "model": model_id,
                "qualified": False,
                "status_code": response.status_code,
                "latency": elapsed,
                "error": (
                    f"HTTP {response.status_code}"
                ),
            }

        # ----------------------------------------------------
        # JSON parsing
        # ----------------------------------------------------

        try:

            data = response.json()

        except ValueError:

            return {
                "model": model_id,
                "qualified": False,
                "status_code": response.status_code,
                "latency": elapsed,
                "error": "Invalid JSON response.",
            }

        # ----------------------------------------------------
        # Extract generated content
        # ----------------------------------------------------

        text = extract_response_text(
            data
        )

        if not text:

            return {
                "model": model_id,
                "qualified": False,
                "status_code": response.status_code,
                "latency": elapsed,
                "error": (
                    "Successful HTTP response "
                    "but no usable content."
                ),
            }

        # ----------------------------------------------------
        # SUCCESS
        # ----------------------------------------------------

        return {
            "model": model_id,
            "qualified": True,
            "status_code": response.status_code,
            "latency": elapsed,
            "error": "",
        }

    except requests.Timeout:

        elapsed = (
            time.perf_counter()
            - started
        )

        return {
            "model": model_id,
            "qualified": False,
            "status_code": None,
            "latency": elapsed,
            "error": "Request timeout.",
        }

    except requests.RequestException as exc:

        elapsed = (
            time.perf_counter()
            - started
        )

        return {
            "model": model_id,
            "qualified": False,
            "status_code": None,
            "latency": elapsed,
            "error": str(exc),
        }


# ============================================================
# QUALIFY ONE MODEL
# ============================================================

def qualify_model(
    model,
    public_lookup,
    user_lookup,
):
    """
    Perform the complete qualification pipeline for ONE model.

    Order:

        1. public catalog
        2. account policy
        3. real runtime request
    """

    model_id = model.get(
        "id",
        "",
    )

    if not model_id:

        return {
            "qualified": False,
            "model": "",
            "reason": "Missing model ID.",
        }

    # --------------------------------------------------------
    # Catalog check
    # --------------------------------------------------------

    catalog_result = (
        check_model_availability(
            model_id,
            public_lookup,
            user_lookup,
        )
    )

    if not catalog_result[
        "eligible"
    ]:

        return {
            **model,
            **catalog_result,
            "qualified": False,
            "runtime_checked": False,
            "runtime_status": "NOT_CHECKED",
        }

    # --------------------------------------------------------
    # Real runtime check
    # --------------------------------------------------------

    runtime_result = (
        runtime_check_model(
            model_id
        )
    )

    if not runtime_result[
        "qualified"
    ]:

        return {
            **model,
            **catalog_result,
            "qualified": False,
            "runtime_checked": True,
            "runtime_status": "FAILED",
            "runtime_status_code":
                runtime_result.get(
                    "status_code"
                ),
            "runtime_latency":
                runtime_result.get(
                    "latency",
                    0.0,
                ),
            "runtime_error":
                runtime_result.get(
                    "error",
                    "",
                ),
        }

    # --------------------------------------------------------
    # Fully qualified
    # --------------------------------------------------------

    return {
        **model,
        **catalog_result,
        "qualified": True,
        "runtime_checked": True,
        "runtime_status": "READY",
        "runtime_status_code":
            runtime_result.get(
                "status_code"
            ),
        "runtime_latency":
            runtime_result.get(
                "latency",
                0.0,
            ),
        "runtime_error": "",
    }


# ============================================================
# QUALIFY SELECTED MODELS
# ============================================================

def qualify_models(
    models,
    public_models=None,
    user_models=None,
    show_progress=False,
):
    """
    Runtime-qualify a selected list of models.

    Returns ONLY models that passed the real runtime test.

    Failed models are intentionally excluded.

    Example:

        input:
            [A, B, C, D]

        runtime:
            A -> success
            B -> 429
            C -> success
            D -> timeout

        return:
            [A, C]
    """

    if not API_KEY:

        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured."
        )

    # --------------------------------------------------------
    # Load catalogs only when not supplied.
    #
    # When candidate_ranker already loaded them, the caller
    # should pass them here to avoid duplicate GET requests.
    # --------------------------------------------------------

    if public_models is None:

        public_models = (
            get_all_models()
        )

    if user_models is None:

        user_models = (
            get_user_models()
        )

    public_lookup = (
        build_model_lookup(
            public_models
        )
    )

    user_lookup = (
        build_model_lookup(
            user_models
        )
    )

    qualified = []

    total = len(models)

    # --------------------------------------------------------
    # Check each selected model exactly once.
    # --------------------------------------------------------

    for index, model in enumerate(
        models,
        1,
    ):

        model_id = model.get(
            "id",
            "",
        )

        result = qualify_model(
            model,
            public_lookup,
            user_lookup,
        )

        if result.get(
            "qualified",
            False,
        ):

            qualified.append(
                result
            )

            if show_progress:

                print(
                    f"[{index}/{total}] "
                    f"READY  {model_id}"
                )

        else:

            # IMPORTANT:
            # Failed models are NOT appended.
            #
            # We intentionally do not print the full
            # error to the user.
            #
            # This keeps runtime failures out of the
            # benchmark/UI flow.

            if show_progress:

                print(
                    f"[{index}/{total}] "
                    f"SKIP   {model_id}"
                )

    return qualified


# ============================================================
# CONVENIENCE FUNCTION
# ============================================================

def qualify_shortlist(
    shortlist,
    public_models=None,
    user_models=None,
):
    """
    Convenience wrapper for the model shortlist produced by
    candidate_ranker.py.
    """

    return qualify_models(
        models=shortlist,
        public_models=public_models,
        user_models=user_models,
        show_progress=False,
    )


# ============================================================
# STANDALONE TEST
# ============================================================

def main():
    """
    Small manual test.

    This is NOT the benchmark.
    It only checks runtime availability.
    """

    print()
    print("=" * 75)
    print(
        "MODEL EVALUATOR — RUNTIME QUALIFICATION"
    )
    print("=" * 75)

    if not API_KEY:

        print()
        print(
            "ERROR: OPENROUTER_API_KEY "
            "is not configured."
        )

        raise SystemExit(1)

    print()
    print(
        "Loading public model catalog..."
    )

    public_models = get_all_models()

    print(
        f"Public models: "
        f"{len(public_models)}"
    )

    print()
    print(
        "Loading account-filtered catalog..."
    )

    user_models = get_user_models()

    print(
        f"Account models: "
        f"{len(user_models)}"
    )

    # --------------------------------------------------------
    # Example:
    # These are ONLY runtime tests.
    # --------------------------------------------------------

    test_ids = [
        "google/gemma-4-26b-a4b-it:free",
        "google/gemma-4-31b-it:free",
    ]

    lookup = build_model_lookup(
        public_models
    )

    selected_models = []

    for model_id in test_ids:

        model = lookup.get(
            model_id
        )

        if model is not None:

            selected_models.append(
                model
            )

    print()
    print(
        "Runtime qualification:"
    )

    qualified = qualify_models(
        models=selected_models,
        public_models=public_models,
        user_models=user_models,
        show_progress=True,
    )

    print()
    print(
        "=" * 75
    )

    print(
        "QUALIFICATION RESULT"
    )

    print(
        "=" * 75
    )

    print(
        f"Selected: "
        f"{len(selected_models)}"
    )

    print(
        f"Qualified: "
        f"{len(qualified)}"
    )

    print()

    for model in qualified:

        print(
            f"READY: "
            f"{model.get('id')}"
        )

    print()
    print(
        "Only READY models will be passed "
        "to the real benchmark."
    )

    print("=" * 75)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except requests.RequestException as exc:

        print()
        print(
            "OPENROUTER REQUEST ERROR"
        )

        print(exc)

        raise SystemExit(1)

    except Exception as exc:

        print()
        print(
            "RUNTIME QUALIFICATION ERROR"
        )

        print(
            f"{type(exc).__name__}: {exc}"
        )

        raise SystemExit(1)