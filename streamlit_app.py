import os
import time

import requests
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import candidate_ranker


# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

API_KEY = os.getenv(
    "OPENROUTER_API_KEY"
)

OPENROUTER_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)

WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
)

LOCATION_NAME = "Lviv, Ukraine"

LATITUDE = 49.8397
LONGITUDE = 24.0297

MAX_OUTPUT_TOKENS = 150

QUALIFICATION_OUTPUT_TOKENS = 8

ESTIMATED_INPUT_TOKENS = 250

DISPLAY_CHAR_LIMIT = 1000

SAFETY_BUDGET = 1.00

REQUEST_TIMEOUT = 90


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Model Evaluator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# UI
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #f6f8fb;
    }

    .block-container {
        max-width: 1450px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid #e5e7eb;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 14px;
        padding: 14px;
    }

    .stButton > button {
        min-height: 44px;
        border-radius: 10px;
        font-weight: 700;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

if "benchmark_results" not in st.session_state:
    st.session_state.benchmark_results = []

if "qualified_models" not in st.session_state:
    st.session_state.qualified_models = []

if "qualification_done" not in st.session_state:
    st.session_state.qualification_done = False

if "run_mode" not in st.session_state:
    st.session_state.run_mode = None


# ============================================================
# HELPERS
# ============================================================

def safe_float(
    value,
    default=0.0,
):
    try:
        return float(value)
    except (
        TypeError,
        ValueError,
    ):
        return default


def category_label(category):

    labels = {
        "FREE": "🟢 FREE",
        "VERY CHEAP": "🟡 VERY CHEAP",
        "CHEAP": "🟠 CHEAP",
        "MID": "🔵 MID",
        "PREMIUM": "🔴 PREMIUM",
    }

    return labels.get(
        category,
        category or "—",
    )


def compact_number(value):

    try:
        value = int(
            value or 0
        )

    except (
        TypeError,
        ValueError,
    ):
        return "—"

    if value >= 1_000_000:
        return (
            f"{value / 1_000_000:.1f}M"
        )

    if value >= 1_000:
        return (
            f"{value / 1_000:.0f}K"
        )

    return str(value)


def normalize_model(model):

    model = dict(model)

    model["id"] = model.get(
        "id",
        "unknown",
    )

    model["name"] = model.get(
        "name",
        model["id"],
    )

    model["category"] = model.get(
        "category",
        "UNKNOWN",
    )

    model["prompt_price"] = safe_float(
        model.get(
            "prompt_price",
            0,
        )
    )

    model["completion_price"] = safe_float(
        model.get(
            "completion_price",
            0,
        )
    )

    model["request_price"] = safe_float(
        model.get(
            "request_price",
            0,
        )
    )

    model["context"] = model.get(
        "context",
        model.get(
            "context_length",
            0,
        ),
    )

    model["available"] = bool(
        model.get(
            "available",
            False,
        )
    )

    model["eligible"] = bool(
        model.get(
            "eligible",
            False,
        )
    )

    model["policy_status"] = model.get(
        "policy_status",
        model.get(
            "data_policy",
            "UNKNOWN",
        ),
    )

    model["metadata_score"] = model.get(
        "metadata_score",
        model.get(
            "score",
            0,
        ),
    )

    existing_cost = model.get(
        "estimated_request_cost"
    )

    if existing_cost is not None:

        model["estimated_request_cost"] = max(
            0.0,
            safe_float(
                existing_cost
            ),
        )

    else:

        model["estimated_request_cost"] = (
            ESTIMATED_INPUT_TOKENS
            * model["prompt_price"]
            +
            MAX_OUTPUT_TOKENS
            * model["completion_price"]
            +
            model["request_price"]
        )

    return model


# ============================================================
# CANDIDATE RANKER
# ============================================================

@st.cache_data(
    ttl=300,
    show_spinner=False,
)
def load_catalog():

    data = (
        candidate_ranker
        .run_candidate_ranking()
    )

    shortlist = [
        normalize_model(model)
        for model in data.get(
            "primary_models",
            [],
        )
    ]

    eligible_models = [
        normalize_model(model)
        for model in data.get(
            "eligible_models",
            [],
        )
    ]

    categories = {}

    for category, models in (
        data.get(
            "categories",
            {},
        ).items()
    ):

        categories[category] = [
            normalize_model(model)
            for model in models
        ]

    return {
        "all_models":
            data.get(
                "all_models",
                [],
            ),

        "technical_candidates":
            data.get(
                "technical_candidates",
                [],
            ),

        "eligible_models":
            eligible_models,

        "categories":
            categories,

        "shortlist":
            shortlist,

        "estimated_max_cost":
            safe_float(
                data.get(
                    "estimated_max_cost",
                    0,
                )
            ),
    }


# ============================================================
# WEATHER
# ============================================================

@st.cache_data(
    ttl=300,
    show_spinner=False,
)
def get_weather():

    response = requests.get(
        WEATHER_URL,
        params={
            "latitude":
                LATITUDE,

            "longitude":
                LONGITUDE,

            "current": (
                "temperature_2m,"
                "apparent_temperature,"
                "relative_humidity_2m,"
                "precipitation,"
                "wind_speed_10m,"
                "weather_code"
            ),

            "timezone":
                "Europe/Kyiv",
        },
        timeout=20,
    )

    response.raise_for_status()

    current = (
        response
        .json()
        .get(
            "current",
            {},
        )
    )

    if not current:
        raise RuntimeError(
            "Weather data is empty."
        )

    return current


def weather_description(code):

    descriptions = {

        0:
            "Clear sky",

        1:
            "Mainly clear",

        2:
            "Partly cloudy",

        3:
            "Overcast",

        45:
            "Fog",

        48:
            "Depositing rime fog",

        51:
            "Light drizzle",

        53:
            "Moderate drizzle",

        55:
            "Dense drizzle",

        61:
            "Slight rain",

        63:
            "Moderate rain",

        65:
            "Heavy rain",

        71:
            "Slight snow",

        73:
            "Moderate snow",

        75:
            "Heavy snow",

        80:
            "Slight rain showers",

        81:
            "Moderate rain showers",

        82:
            "Violent rain showers",

        95:
            "Thunderstorm",

        96:
            "Thunderstorm with slight hail",

        99:
            "Thunderstorm with heavy hail",
    }

    return descriptions.get(
        code,
        "Unknown",
    )


# ============================================================
# BENCHMARK PROMPT
# ============================================================

def build_prompt(weather):

    return f"""
You are generating a short creative song.

Task:
Weather song generation.

Location:
Lviv, Ukraine.

Current weather:
- Condition: {
    weather_description(
        weather["weather_code"]
    )
}
- Temperature: {
    weather["temperature_2m"]
} °C
- Feels like: {
    weather["apparent_temperature"]
} °C
- Humidity: {
    weather["relative_humidity_2m"]
} %
- Precipitation: {
    weather["precipitation"]
} mm
- Wind speed: {
    weather["wind_speed_10m"]
} km/h

Requirements:
- Clearly reflect the current weather.
- Be creative.
- Sound natural.
- Have a recognizable song-like structure.
- Contain only the song.
- Do not explain the task.
- Do not mention that you are an AI.

Generate the song now.
""".strip()


# ============================================================
# RESPONSE PARSING
# ============================================================

def extract_generated_text(data):

    choices = data.get(
        "choices"
    ) or []

    if not choices:
        return None

    choice = choices[0] or {}

    message = (
        choice.get(
            "message"
        )
        or {}
    )

    content = message.get(
        "content"
    )

    if (
        isinstance(
            content,
            str,
        )
        and content.strip()
    ):

        return content.strip()

    if isinstance(
        content,
        list,
    ):

        parts = []

        for item in content:

            if (
                isinstance(
                    item,
                    str,
                )
                and item.strip()
            ):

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

                if (
                    isinstance(
                        text,
                        str,
                    )
                    and text.strip()
                ):

                    parts.append(
                        text.strip()
                    )

        text = (
            "\n".join(parts)
            .strip()
        )

        if text:
            return text

    fallback = choice.get(
        "text"
    )

    if (
        isinstance(
            fallback,
            str,
        )
        and fallback.strip()
    ):

        return fallback.strip()

    return None


# ============================================================
# OPENROUTER REQUEST
# ============================================================

def request_model(
    model,
    prompt,
    max_tokens,
):

    if not API_KEY:
        return None

    headers = {

        "Authorization":
            f"Bearer {API_KEY}",

        "Content-Type":
            "application/json",

        "HTTP-Referer":
            "http://localhost:8501",

        "X-Title":
            "Model Evaluator",
    }

    payload = {

        "model":
            model["id"],

        "messages": [

            {
                "role":
                    "user",

                "content":
                    prompt,
            }

        ],

        "max_tokens":
            max_tokens,

        "temperature":
            0.9,

        "usage": {
            "include":
                True,
        },
    }

    started = (
        time.perf_counter()
    )

    try:

        response = requests.post(
            OPENROUTER_URL,
            headers=headers,
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )

        elapsed = (
            time.perf_counter()
            -
            started
        )

        if not response.ok:
            return None

        data = response.json()

        text = extract_generated_text(
            data
        )

        if not text:
            return None

        usage = (
            data.get(
                "usage"
            )
            or {}
        )

        input_tokens = int(
            usage.get(
                "prompt_tokens",
                0,
            )
            or 0
        )

        output_tokens = int(
            usage.get(
                "completion_tokens",
                0,
            )
            or 0
        )

        reported_cost = usage.get(
            "cost"
        )

        if reported_cost is None:

            reported_cost = usage.get(
                "total_cost"
            )

        if reported_cost is None:

            cost = (
                input_tokens
                * model["prompt_price"]
                +
                output_tokens
                * model["completion_price"]
                +
                model["request_price"]
            )

        else:

            cost = safe_float(
                reported_cost
            )

        return {

            "text":
                text,

            "input_tokens":
                input_tokens,

            "output_tokens":
                output_tokens,

            "cost":
                cost,

            "time":
                elapsed,
        }

    except (
        requests.RequestException,
        ValueError,
        TypeError,
    ):

        return None


# ============================================================
# COST
# ============================================================

def estimate_cost(
    models,
    output_tokens,
):

    total = 0.0

    for model in models:

        total += (
            ESTIMATED_INPUT_TOKENS
            * model["prompt_price"]
            +
            output_tokens
            * model["completion_price"]
            +
            model["request_price"]
        )

    return total


# ============================================================
# RUNTIME QUALIFICATION
# ============================================================

def qualify_models(
    models,
    prompt,
    progress,
):

    ready = []

    total = len(
        models
    )

    for index, model in enumerate(
        models,
        1,
    ):

        progress.progress(
            index / total,
            text=(
                f"Checking runtime "
                f"{index}/{total}"
            ),
        )

        probe = request_model(
            model,
            prompt,
            QUALIFICATION_OUTPUT_TOKENS,
        )

        if probe is None:
            continue

        qualified = dict(
            model
        )

        qualified[
            "runtime_ready"
        ] = True

        qualified[
            "qualification_cost"
        ] = probe[
            "cost"
        ]

        ready.append(
            qualified
        )

    return ready


# ============================================================
# AUTOMATIC EVALUATION
# ============================================================

def evaluate_text(
    text,
    weather,
):

    words = text.split()

    lower = text.lower()

    weather_terms = [

        "weather",
        "temperature",
        "degree",
        "degrees",
        "sun",
        "sunny",
        "cloud",
        "cloudy",
        "rain",
        "rainy",
        "wind",
        "breeze",
        "storm",
        "snow",
        "sky",

        "погода",
        "температур",
        "сонц",
        "хмар",
        "дощ",
        "вітер",
        "небо",
    ]

    if any(
        term in lower
        for term in weather_terms
    ):

        weather_score = 100

    else:

        weather_score = 55

    structure_terms = [

        "verse",
        "chorus",
        "bridge",
        "verse 1",
        "verse 2",

        "куплет",
        "приспів",
    ]

    structure_matches = sum(
        1
        for term in structure_terms
        if term in lower
    )

    if structure_matches >= 2:

        structure_score = 95

    elif structure_matches == 1:

        structure_score = 75

    elif len(words) > 35:

        structure_score = 55

    else:

        structure_score = 35

    if len(words) >= 90:

        naturalness = 95

    elif len(words) >= 60:

        naturalness = 90

    elif len(words) >= 40:

        naturalness = 82

    elif len(words) >= 20:

        naturalness = 68

    else:

        naturalness = 45

    cleaned_words = [

        word.strip(
            ".,!?;:()[]\"'"
        ).lower()

        for word in words

        if word.strip(
            ".,!?;:()[]\"'"
        )
    ]

    diversity = (
        len(
            set(
                cleaned_words
            )
        )
        /
        max(
            1,
            len(
                cleaned_words
            ),
        )
    )

    creativity = int(
        min(
            100,
            40 + diversity * 75,
        )
    )

    bad_phrases = [

        "as an ai",
        "i am an ai",
        "here is",
        "the task",
        "this song",
        "i cannot",
        "i can't",
        "explanation",
        "sure,",
        "of course",
    ]

    violations = sum(
        1
        for phrase in bad_phrases
        if phrase in lower
    )

    instruction_score = max(
        0,
        100 - violations * 25,
    )

    overall = round(
        (
            creativity
            +
            weather_score
            +
            structure_score
            +
            naturalness
            +
            instruction_score
        )
        / 5
    )

    return {

        "creativity":
            creativity,

        "weather_relevance":
            weather_score,

        "song_structure":
            structure_score,

        "naturalness":
            naturalness,

        "instruction_following":
            instruction_score,

        "overall":
            overall,
    }


# ============================================================
# RESET
# ============================================================

def reset_run():

    st.session_state[
        "benchmark_results"
    ] = []

    st.session_state[
        "qualified_models"
    ] = []

    st.session_state[
        "qualification_done"
    ] = False

    st.session_state[
        "run_mode"
    ] = None


# ============================================================
# API KEY
# ============================================================

if not API_KEY:

    st.error(
        "OPENROUTER_API_KEY is not configured."
    )

    st.stop()


# ============================================================
# LOAD CATALOG
# ============================================================

try:

    with st.spinner(
        "Loading model catalog..."
    ):

        ranker = load_catalog()

except Exception:

    st.error(
        "Unable to load model catalog."
    )

    st.stop()


all_models = ranker[
    "all_models"
]

technical_candidates = ranker[
    "technical_candidates"
]

eligible_models = ranker[
    "eligible_models"
]

categories = ranker[
    "categories"
]

shortlist = ranker[
    "shortlist"
]


# ============================================================
# WEATHER
# ============================================================

try:

    weather = get_weather()

except Exception:

    weather = None


# ============================================================
# HEADER
# ============================================================

st.title(
    "🤖 Model Evaluator"
)

st.caption(
    "Automated model discovery, runtime qualification, "
    "benchmarking and comparative evaluation."
)

st.success(
    "🟢 OpenRouter API connected"
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header(
        "Benchmark"
    )

    st.caption(
        "Choose what you want to run."
    )

    st.divider()

    run_free = st.button(
        "🟢 Run FREE only",
        use_container_width=True,
        type="primary",
    )

    run_all = st.button(
        "🔵 Run ALL selected",
        use_container_width=True,
    )

    st.divider()

    st.caption(
        "Safety budget"
    )

    st.metric(
        "Limit",
        f"${SAFETY_BUDGET:.2f}",
    )

    st.caption(
        "Models unavailable at runtime "
        "are excluded automatically."
    )


# ============================================================
# BENCHMARK EXECUTION
# ============================================================

if run_free or run_all:

    reset_run()

    if run_free:

        mode = "FREE"

    else:

        mode = "ALL"

    st.session_state[
        "run_mode"
    ] = mode

    if mode == "FREE":

        selected_models = [

            model

            for model in shortlist

            if model["category"] == "FREE"

            and model["available"]

            and model["eligible"]
        ]

    else:

        selected_models = [

            model

            for model in shortlist

            if model["available"]

            and model["eligible"]
        ]

    if not selected_models:

        st.warning(
            "No eligible models are available."
        )

    elif weather is None:

        st.warning(
            "Weather data is unavailable."
        )

    else:

        prompt = build_prompt(
            weather
        )

        qualification_estimate = (
            estimate_cost(
                selected_models,
                QUALIFICATION_OUTPUT_TOKENS,
            )
        )

        benchmark_estimate = (
            estimate_cost(
                selected_models,
                MAX_OUTPUT_TOKENS,
            )
        )

        maximum_estimate = (
            qualification_estimate
            +
            benchmark_estimate
        )

        if (
            maximum_estimate
            >
            SAFETY_BUDGET
        ):

            st.error(
                "Benchmark blocked: estimated "
                "maximum cost exceeds the "
                "$1 safety budget."
            )

        else:

            progress = st.progress(
                0,
                text=(
                    "Checking runtime availability..."
                ),
            )

            ready = qualify_models(
                selected_models,
                prompt,
                progress,
            )

            progress.empty()

            st.session_state[
                "qualified_models"
            ] = ready

            st.session_state[
                "qualification_done"
            ] = True

            if not ready:

                st.info(
                    "No selected models are "
                    "currently available for "
                    "benchmarking."
                )

            else:

                qualification_actual = sum(
                    safe_float(
                        model.get(
                            "qualification_cost",
                            0,
                        )
                    )
                    for model in ready
                )

                remaining_budget = (
                    SAFETY_BUDGET
                    -
                    qualification_actual
                )

                ready_estimate = (
                    estimate_cost(
                        ready,
                        MAX_OUTPUT_TOKENS,
                    )
                )

                if (
                    ready_estimate
                    >
                    remaining_budget
                ):

                    st.error(
                        "Benchmark blocked: the "
                        "remaining safety budget "
                        "is insufficient."
                    )

                else:

                    results = []

                    progress = st.progress(
                        0,
                        text=(
                            "Running benchmark..."
                        ),
                    )

                    for index, model in enumerate(
                        ready,
                        1,
                    ):

                        progress.progress(
                            index / len(ready),
                            text=(
                                f"Benchmarking "
                                f"{index}/{len(ready)}"
                            ),
                        )

                        result = request_model(
                            model,
                            prompt,
                            MAX_OUTPUT_TOKENS,
                        )

                        if result is None:
                            continue

                        evaluation = (
                            evaluate_text(
                                result["text"],
                                weather,
                            )
                        )

                        results.append(
                            {
                                "model":
                                    model["id"],

                                "name":
                                    model["name"],

                                "category":
                                    model["category"],

                                "full_text":
                                    result["text"],

                                "input_tokens":
                                    result[
                                        "input_tokens"
                                    ],

                                "output_tokens":
                                    result[
                                        "output_tokens"
                                    ],

                                "cost":
                                    result[
                                        "cost"
                                    ],

                                "time":
                                    result[
                                        "time"
                                    ],

                                "evaluation":
                                    evaluation,
                            }
                        )

                    progress.empty()

                    st.session_state[
                        "benchmark_results"
                    ] = results

                    st.session_state[
                        "benchmark_ran"
                    ] = True


# ============================================================
# TABS
# ============================================================

(
    tab_pretest,
    tab_before,
    tab_weather,
    tab_songs,
    tab_final,
) = st.tabs(
    [
        "🔎 Pre-testing",
        "⚖️ Before Benchmark",
        "🌤 Weather",
        "🎵 Generated Songs",
        "📊 Final Comparison",
    ]
)


# ============================================================
# PRE-TESTING
# ============================================================

with tab_pretest:

    st.header(
        "🔎 Pre-testing"
    )

    st.caption(
        "Catalog filtering before runtime testing."
    )

    columns = st.columns(4)

    columns[0].metric(
        "OpenRouter catalog",
        len(all_models),
    )

    columns[1].metric(
        "Technical",
        len(technical_candidates),
    )

    columns[2].metric(
        "Eligible",
        len(eligible_models),
    )

    columns[3].metric(
        "Selected",
        len(shortlist),
    )

    st.divider()

    estimated = ranker[
        "estimated_max_cost"
    ]

    remaining = (
        SAFETY_BUDGET
        -
        estimated
    )

    columns = st.columns(3)

    columns[0].metric(
        "Estimated benchmark",
        f"${estimated:.6f}",
    )

    columns[1].metric(
        "Safety budget",
        f"${SAFETY_BUDGET:.2f}",
    )

    columns[2].metric(
        "Remaining",
        f"${remaining:.6f}",
    )

    st.divider()

    st.subheader(
        "Selected benchmark models"
    )

    rows = []

    for index, model in enumerate(
        shortlist,
        1,
    ):

        rows.append(
            {
                "#":
                    index,

                "Model":
                    model["name"],

                "Model ID":
                    model["id"],

                "Category":
                    category_label(
                        model["category"]
                    ),

                "Context":
                    compact_number(
                        model["context"]
                    ),

                "Input / 1M":
                    (
                        f"$"
                        f"{model['prompt_price'] * 1_000_000:.4f}"
                    ),

                "Output / 1M":
                    (
                        f"$"
                        f"{model['completion_price'] * 1_000_000:.4f}"
                    ),
            }
        )

    if rows:

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info(
            "No eligible models were selected."
        )


# ============================================================
# BEFORE BENCHMARK
# ============================================================

with tab_before:

    st.header(
        "⚖️ Before Benchmark"
    )

    st.caption(
        "Only models that pass a real runtime "
        "request can enter the benchmark."
    )

    if not st.session_state[
        "qualification_done"
    ]:

        st.info(
            "Run a benchmark from the "
            "left panel to perform "
            "runtime qualification."
        )

    else:

        ready = (
            st.session_state[
                "qualified_models"
            ]
        )

        if (
            st.session_state[
                "run_mode"
            ]
            ==
            "FREE"
        ):

            candidate_count = len(
                [
                    model
                    for model in shortlist
                    if (
                        model["category"]
                        == "FREE"
                    )
                    and model["available"]
                    and model["eligible"]
                ]
            )

        else:

            candidate_count = len(
                [
                    model
                    for model in shortlist
                    if model["available"]
                    and model["eligible"]
                ]
            )

        columns = st.columns(3)

        columns[0].metric(
            "Candidates",
            candidate_count,
        )

        columns[1].metric(
            "Runtime ready",
            len(ready),
        )

        columns[2].metric(
            "Successful generations",
            len(
                st.session_state[
                    "benchmark_results"
                ]
            ),
        )

        if ready:

            rows = []

            for index, model in enumerate(
                ready,
                1,
            ):

                rows.append(
                    {
                        "#":
                            index,

                        "Model":
                            model["name"],

                        "Category":
                            category_label(
                                model["category"]
                            ),

                        "Runtime":
                            "READY",
                    }
                )

            st.dataframe(
                pd.DataFrame(rows),
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info(
                "No models passed runtime qualification."
            )


# ============================================================
# WEATHER
# ============================================================

with tab_weather:

    st.header(
        "🌤 Weather"
    )

    if weather is None:

        st.info(
            "Weather data is unavailable."
        )

    else:

        st.subheader(
            f"📍 {LOCATION_NAME}"
        )

        columns = st.columns(5)

        values = [

            (
                "Temperature",
                f"{weather['temperature_2m']} °C",
            ),

            (
                "Feels like",
                f"{weather['apparent_temperature']} °C",
            ),

            (
                "Humidity",
                f"{weather['relative_humidity_2m']} %",
            ),

            (
                "Wind",
                f"{weather['wind_speed_10m']} km/h",
            ),

            (
                "Precipitation",
                f"{weather['precipitation']} mm",
            ),
        ]

        for column, item in zip(
            columns,
            values,
        ):

            column.metric(
                item[0],
                item[1],
            )

        st.info(
            "Condition: "
            +
            weather_description(
                weather[
                    "weather_code"
                ]
            )
        )

        st.divider()

        st.subheader(
            "Benchmark prompt"
        )

        st.code(
            build_prompt(
                weather
            ),
            language="text",
        )


# ============================================================
# GENERATED SONGS
# ============================================================

with tab_songs:

    st.header(
        "🎵 Generated Songs"
    )

    st.caption(
        "Only successful benchmark "
        "generations are displayed."
    )

    results = (
        st.session_state[
            "benchmark_results"
        ]
    )

    if not results:

        st.info(
            "No successful benchmark "
            "generations yet."
        )

    else:

        for index, result in enumerate(
            results,
            1,
        ):

            st.subheader(
                f"{index}. "
                f"{result['name']}"
            )

            st.caption(
                result["model"]
            )

            st.text_area(
                "Generated text",
                value=(
                    result["full_text"]
                    [
                        :DISPLAY_CHAR_LIMIT
                    ]
                ),
                height=300,
                disabled=True,
                key=(
                    f"song_"
                    f"{index}_"
                    f"{result['model']}"
                ),
            )

            columns = st.columns(4)

            columns[0].metric(
                "Input tokens",
                result[
                    "input_tokens"
                ],
            )

            columns[1].metric(
                "Output tokens",
                result[
                    "output_tokens"
                ],
            )

            columns[2].metric(
                "Latency",
                (
                    f"{result['time']:.2f} s"
                ),
            )

            columns[3].metric(
                "Actual cost",
                (
                    f"${result['cost']:.8f}"
                ),
            )

            evaluation = (
                result[
                    "evaluation"
                ]
            )

            st.markdown(
                "#### Automatic evaluation"
            )

            columns = st.columns(6)

            scores = [

                (
                    "Creativity",
                    evaluation[
                        "creativity"
                    ],
                ),

                (
                    "Weather",
                    evaluation[
                        "weather_relevance"
                    ],
                ),

                (
                    "Structure",
                    evaluation[
                        "song_structure"
                    ],
                ),

                (
                    "Naturalness",
                    evaluation[
                        "naturalness"
                    ],
                ),

                (
                    "Instructions",
                    evaluation[
                        "instruction_following"
                    ],
                ),

                (
                    "Overall",
                    evaluation[
                        "overall"
                    ],
                ),
            ]

            for column, item in zip(
                columns,
                scores,
            ):

                column.metric(
                    item[0],
                    f"{item[1]}/100",
                )

            st.divider()


# ============================================================
# FINAL COMPARISON
# ============================================================

with tab_final:

    st.header(
        "📊 Final Comparison"
    )

    st.caption(
        "Only successful benchmark "
        "generations are included."
    )

    results = (
        st.session_state[
            "benchmark_results"
        ]
    )

    if not results:

        st.info(
            "Run a benchmark first."
        )

    else:

        ordered = sorted(
            results,
            key=lambda result:
                result[
                    "evaluation"
                ][
                    "overall"
                ],
            reverse=True,
        )

        rows = []

        for index, result in enumerate(
            ordered,
            1,
        ):

            evaluation = (
                result[
                    "evaluation"
                ]
            )

            rows.append(
                {
                    "Rank":
                        index,

                    "Model":
                        result["name"],

                    "Category":
                        category_label(
                            result["category"]
                        ),

                    "Creativity":
                        evaluation[
                            "creativity"
                        ],

                    "Weather":
                        evaluation[
                            "weather_relevance"
                        ],

                    "Structure":
                        evaluation[
                            "song_structure"
                        ],

                    "Naturalness":
                        evaluation[
                            "naturalness"
                        ],

                    "Instructions":
                        evaluation[
                            "instruction_following"
                        ],

                    "Overall":
                        evaluation[
                            "overall"
                        ],

                    "Latency":
                        (
                            f"{result['time']:.2f} s"
                        ),

                    "Cost":
                        (
                            f"${result['cost']:.8f}"
                        ),
                }
            )

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
            hide_index=True,
        )

        winner = ordered[0]

        total_cost = sum(
            result["cost"]
            for result in results
        )

        columns = st.columns(3)

        columns[0].metric(
            "Successful models",
            len(results),
        )

        columns[1].metric(
            "Actual cost",
            f"${total_cost:.8f}",
        )

        columns[2].metric(
            "Winner score",
            (
                f"{winner['evaluation']['overall']}"
                f"/100"
            ),
        )

        st.success(
            f"🏆 Winner: "
            f"{winner['name']} — "
            f"{winner['evaluation']['overall']}/100"
        )