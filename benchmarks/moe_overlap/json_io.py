import json


def load_json(path):
    """Reject ambiguous or misspelled configuration before loading Torch."""

    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate configuration field: {key}")
            result[key] = value
        return result

    if path.stat().st_size > 65536:
        raise ValueError("Configuration exceeds 64 KiB")
    raw = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a JSON object")
    return raw
