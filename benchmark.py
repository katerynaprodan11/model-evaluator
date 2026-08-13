import os
import time

import requests
from dotenv import load_dotenv

from availability_check import (
    qualify_models,
)


# ============================================================
# MODEL EVALUATOR — BENCHMARK ENGINE
# ============================================================

load_dotenv()

API_KEY = os.getenv(
    "OPENROUTER_API_KEY"
)

OPENROUTER_CHAT_URL = (
    "https://openrouter.ai/api/v1/chat/completions"
)

WEATHER_URL = (
    "https://api.open-meteo.com/v1/forecast"
)


# ============================================================
# SAFETY
# ============================================================

SAFETY_BUDGET = 1.00

MAX_MODELS = 6

MAX_OUTPUT_TOKENS = 150

ESTIMATED_INPUT_TOKENS = 250

REQUEST_TIMEOUT = 60

# ------------------------------------------------------------
# IMPORTANT
#
# During development this MUST remain True.
#
# Paid models are not benchmarked yet.
# ------------------------------------------------------------

FREE_ONLY = True


# ============================================================
# LOCATION
# ============================================================

LOCATION_NAME = "Lviv, Ukraine"

LATITUDE = 49.8397

LONGITUDE = 24.0297


# ============================================================
# WEATHER DESCRIPTION
# ============================================================

WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    56: "light freezing drizzle",
    57: "dense freezing drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "light freezing rain",
    67: "heavy freezing rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "slight snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with slight hail",
    99: "thunderstorm with heavy hail",
}


# ============================================================
# WEATHER
# ============================================================

def get_weather():
    """
    Get current weather for Lviv.
    """

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "current": (
            "temperature_2m,"
            "apparent_temperature,"
            "relative_humidity_2m,"
            "precipitation,"
            "wind_speed_10m,"
            "weather_code"
        ),
        "timezone": "Europe/Kyiv",
    }

    response = requests.get(
        WEATHER_URL,
        params=params,
        timeout=20,
    )

    response.raise_for_status()

    data = response.json()

    current = data.get(
        "current"
    )

    if not current:
        raise RuntimeError(
            "Weather API returned no current data."
        )

    return current


def weather_description(code):
    return WEATHER_CODES.get(
        code,
        "unknown weather conditions",
    )


# ============================================================
# PROMPT
# ============================================================

def build_prompt(weather):
    """
    Identical benchmark prompt for every model.
    """

    condition = weather_description(
        weather.get("weather_code")
    )

    return f"""
You are generating a short creative song.

Task:
Weather song generation.

Location:
{LOCATION_NAME}.

Current weather:
- Condition: {condition}
- Temperature: {weather.get("temperature_2m")} °C
- Feels like: {weather.get("apparent_temperature")} °C
- Humidity: {weather.get("relative_humidity_2m")} %
- Precipitation: {weather.get("precipitation")} mm
- Wind speed: {weather.get("wind_speed_10m")} km/h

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
# RESPONSE EXTRACTION
# ============================================================

def extract_text(data):
    choices = data.get(
        "choices",
        [],
    ) or []

    if not choices:
        return None

    choice = choices[0] or {}

    message = (
        choice.get("message")
        or {}
    )

    content = message.get(
        "content"
    )

    if isinstance(
        content,
        str,
    ):
        text = content.strip()

        if text:
            return text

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
                ) and text.strip():

                    parts.append(
                        text.strip()
                    )

        result = "\n".join(
            parts
        ).strip()

        if result:
            return result

    fallback = choice.get(
        "text"
    )

    if isinstance(
        fallback,
        str,
    ) and fallback.strip():

        return fallback.strip()

    return None


# ============================================================
# COST
# ============================================================

def calculate_cost(
    model,
    input_tokens,
    output_tokens,
):
    input_price = float(
        model.get(
            "prompt_price",
            0,
        ) or 0
    )

    output_price = float(
        model.get(
            "completion_price",
            0,
        ) or 0
    )

    request_price = float(
        model.get(
            "request_price",
            0,
        ) or 0
    )

    return (
        input_tokens * input_price
        + output_tokens * output_price
        + request_price
    )


# ============================================================
# ONE BENCHMARK REQUEST
# ============================================================

def generate_song(
    model,
    prompt,
):
    """
    Send exactly one real benchmark request.

    This function is called ONLY after runtime
    qualification.
    """

    if not API_KEY:

        raise RuntimeError(
            "OPENROUTER_API_KEY is not configured."
        )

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
        "model": model["id"],

        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],

        "max_tokens":
            MAX_OUTPUT_TOKENS,

        "temperature":
            0.9,

        "usage": {
            "include": True,
        },
    }

    started = time.perf_counter()

    response = requests.post(
        OPENROUTER_CHAT_URL,
        headers=headers,
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )

    elapsed = (
        time.perf_counter()
        - started
    )

    response.raise_for_status()

    data = response.json()

    text = extract_text(
        data
    )

    if not text:

        raise RuntimeError(
            "Model returned no usable generated text."
        )

    usage = data.get(
        "usage",
        {},
    ) or {}

    input_tokens = int(
        usage.get(
            "prompt_tokens",
            0,
        ) or 0
    )

    output_tokens = int(
        usage.get(
            "completion_tokens",
            0,
        ) or 0
    )

    actual_cost = usage.get(
        "cost"
    )

    if actual_cost is None:

        actual_cost = (
            usage.get(
                "total_cost"
            )
        )

    if actual_cost is None:

        actual_cost = calculate_cost(
            model,
            input_tokens,
            output_tokens,
        )

    return {
        "model": model["id"],
        "name": model["name"],
        "text": text,
        "full_text": text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": (
            input_tokens
            + output_tokens
        ),
        "cost": float(
            actual_cost or 0
        ),
        "latency": elapsed,
        "status_code":
            response.status_code,
    }


# ============================================================
# LOCAL EVALUATION
# ============================================================

def evaluate_text(
    text,
    weather,
):
    """
    Transparent deterministic evaluation.

    This is NOT an LLM judge.

    Scores:
        Creativity
        Weather
        Structure
        Naturalness
        Instructions
    """

    text = (
        text
        or ""
    ).strip()

    lower = text.lower()

    # --------------------------------------------------------
    # WEATHER
    # --------------------------------------------------------

    weather_score = 0

    temperature = weather.get(
        "temperature_2m"
    )

    condition = weather_description(
        weather.get(
            "weather_code"
        )
    ).lower()

    weather_terms = [
        condition,
        "weather",
        "sky",
        "cloud",
        "clouds",
        "sun",
        "rain",
        "wind",
        "summer",
        "winter",
        "temperature",
    ]

    matches = sum(
        1
        for term in weather_terms
        if term
        and term in lower
    )

    weather_score = min(
        100,
        40 + matches * 10,
    )

    if temperature is not None:

        temperature_text = str(
            int(
                round(
                    float(
                        temperature
                    )
                )
            )
        )

        if temperature_text in text:
            weather_score = min(
                100,
                weather_score + 20,
            )

    # --------------------------------------------------------
    # STRUCTURE
    # --------------------------------------------------------

    structure_score = 40

    structure_markers = [
        "verse",
        "chorus",
        "bridge",
        "pre-chorus",
        "hook",
    ]

    marker_count = sum(
        1
        for marker
        in structure_markers
        if marker in lower
    )

    structure_score += min(
        50,
        marker_count * 20,
    )

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    if len(lines) >= 6:
        structure_score += 10

    structure_score = min(
        100,
        structure_score,
    )

    # --------------------------------------------------------
    # CREATIVITY
    # --------------------------------------------------------

    words = [
        word.strip(
            ".,!?;:\"'()[]"
        ).lower()
        for word in text.split()
    ]

    words = [
        word
        for word in words
        if word
    ]

    unique_words = len(
        set(words)
    )

    total_words = len(
        words
    )

    if total_words:

        diversity = (
            unique_words
            / total_words
        )

    else:

        diversity = 0

    creativity = round(
        min(
            100,
            50 + diversity * 70,
        )
    )

    # --------------------------------------------------------
    # NATURALNESS
    # --------------------------------------------------------

    naturalness = 70

    if len(text) >= 250:
        naturalness += 10

    if len(text) >= 400:
        naturalness += 10

    if "\n" in text:
        naturalness += 5

    if total_words >= 50:
        naturalness += 5

    naturalness = min(
        100,
        naturalness,
    )

    # --------------------------------------------------------
    # INSTRUCTIONS
    # --------------------------------------------------------

    instruction = 100

    forbidden_phrases = [
        "as an ai",
        "i am an ai",
        "here is your song",
        "the task",
        "i cannot",
        "i can't",
    ]

    violations = sum(
        1
        for phrase
        in forbidden_phrases
        if phrase in lower
    )

    instruction -= (
        violations * 25
    )

    instruction = max(
        0,
        instruction,
    )

    # --------------------------------------------------------
    # OVERALL
    # --------------------------------------------------------

    overall = round(
        (
            creativity
            + weather_score
            + structure_score
            + naturalness
            + instruction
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
            instruction,

        "overall":
            overall,
    }


# ============================================================
# FREE FILTER
# ============================================================

def filter_free_models(
    models,
):
    return [
        model
        for model in models
        if model.get(
            "category"
        ) == "FREE"
    ]


# ============================================================
# RUNTIME QUALIFICATION
# ============================================================

def qualify_for_benchmark(
    models,
    public_models=None,
    user_models=None,
):
    """
    Runtime gate.

    Only models that successfully answer the tiny
    qualification request are returned.
    """

    if FREE_ONLY:

        models = filter_free_models(
            models
        )

    models = models[
        :MAX_MODELS
    ]

    if not models:

        return []

    return qualify_models(
        models=models,
        public_models=public_models,
        user_models=user_models,
        show_progress=False,
    )


# ============================================================
# MAIN BENCHMARK FUNCTION
# ============================================================

def run_benchmark(
    models,
    public_models=None,
    user_models=None,
):
    """
    Complete benchmark flow:

        selected candidates
              ↓
        FREE filter
              ↓
        runtime qualification
              ↓
        weather
              ↓
        identical prompt
              ↓
        generation
              ↓
        evaluation
    """

    if not models:

        return {
            "results": [],
            "qualified_models": [],
            "weather": None,
            "prompt": None,
            "estimated_cost": 0.0,
            "actual_cost": 0.0,
        }

    # --------------------------------------------------------
    # FREE ONLY
    # --------------------------------------------------------

    if FREE_ONLY:

        models = filter_free_models(
            models
        )

    models = models[
        :MAX_MODELS
    ]

    # --------------------------------------------------------
    # RUNTIME QUALIFICATION
    # --------------------------------------------------------

    qualified_models = (
        qualify_for_benchmark(
            models,
            public_models,
            user_models,
        )
    )

    if not qualified_models:

        return {
            "results": [],
            "qualified_models": [],
            "weather": None,
            "prompt": None,
            "estimated_cost": 0.0,
            "actual_cost": 0.0,
        }

    # --------------------------------------------------------
    # WEATHER
    # --------------------------------------------------------

    weather = get_weather()

    prompt = build_prompt(
        weather
    )

    # --------------------------------------------------------
    # BUDGET
    # --------------------------------------------------------

    estimated_cost = sum(
        float(
            model.get(
                "estimated_request_cost",
                0,
            )
            or 0
        )
        for model in qualified_models
    )

    if estimated_cost > SAFETY_BUDGET:

        raise RuntimeError(
            "Benchmark blocked: estimated "
            "cost exceeds safety budget."
        )

    # --------------------------------------------------------
    # BENCHMARK
    # --------------------------------------------------------

    results = []

    for model in qualified_models:

        result = generate_song(
            model,
            prompt,
        )

        result["category"] = (
            model.get(
                "category"
            )
        )

        result["evaluation"] = (
            evaluate_text(
                result["full_text"],
                weather,
            )
        )

        results.append(
            result
        )

    actual_cost = sum(
        result.get(
            "cost",
            0,
        )
        for result in results
    )

    return {
        "results": results,
        "qualified_models":
            qualified_models,
        "weather": weather,
        "prompt": prompt,
        "estimated_cost":
            estimated_cost,
        "actual_cost":
            actual_cost,
    }


# ============================================================
# STANDALONE
# ============================================================

if __name__ == "__main__":

    print(
        "Benchmark engine loaded."
    )

    print(
        "FREE_ONLY =",
        FREE_ONLY,
    )

    print(
        "No standalone benchmark is "
        "started automatically."
    )