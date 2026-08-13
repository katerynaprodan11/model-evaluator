from model_discovery import get_models


def filter_models(models):
    candidates = []

    for model in models:
        architecture = model.get("architecture", {})
        pricing = model.get("pricing", {})

        input_modalities = architecture.get("input_modalities", [])
        output_modalities = architecture.get("output_modalities", [])

        prompt_price = pricing.get("prompt")
        completion_price = pricing.get("completion")

        if "text" not in input_modalities:
            continue

        if "text" not in output_modalities:
            continue

        if model.get("context_length", 0) < 8000:
            continue

        if prompt_price is None or completion_price is None:
            continue

        candidates.append(model)

    return candidates


if __name__ == "__main__":
    models = get_models()
    candidates = filter_models(models)

    print(f"All models: {len(models)}")
    print(f"Candidates: {len(candidates)}")
    print()

    for model in candidates[:20]:
        print(
            model["id"],
            "| context:", model["context_length"],
            "| input:", model["pricing"]["prompt"],
            "| output:", model["pricing"]["completion"],
        )