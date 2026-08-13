TASK_PROFILE = {
    "name": "Weather song generation",

    "description": (
        "Generate a creative song about today's weather in Lviv."
    ),

    "input_modality": "text",
    "output_modality": "text",

    "min_context": 8000,

    "requirements": {
        "creativity": True,
        "reasoning": False,
        "structured_output": False,
    },
}


if __name__ == "__main__":
    print("Task:", TASK_PROFILE["name"])
    print("Description:", TASK_PROFILE["description"])
    print("Input:", TASK_PROFILE["input_modality"])
    print("Output:", TASK_PROFILE["output_modality"])
    print("Requirements:")

    for key, value in TASK_PROFILE["requirements"].items():
        print(f"  {key}: {value}")