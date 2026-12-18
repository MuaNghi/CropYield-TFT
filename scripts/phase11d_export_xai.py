import csv
import json
from pathlib import Path

ROOT = Path.cwd()

REPORT = (
    ROOT
    / "reports/phase09a/20261218_083954_098136"
)

DESTINATION = (
    ROOT / "app/static/research-xai.json"
)

needed = {
    "model",
    "component",
    "feature",
    "mean_weight_pct"
}

export = {
    "available": False,
    "scope": "validation_2020_2021",
    "groups": {}
}

for path in sorted(REPORT.rglob("*.csv")):

    try:

        with path.open(
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            if not needed.issubset(
                set(reader.fieldnames or [])
            ):

                continue

            rows = [
                row
                for row in reader
                if row["model"] in {
                    "TFT_Base",
                    "TFT_Full"
                }
            ]

        if not rows:
            continue

        groups = {}

        unique = set()

        valid = True

        for row in rows:

            component = row["component"]

            key = (
                component,
                row["feature"]
            )

            if key in unique:

                valid = False
                break

            unique.add(key)

            value = float(
                row["mean_weight_pct"]
            )

            if not 0 <= value <= 100:

                valid = False
                break

            groups.setdefault(
                component, []
            ).append({
                "feature": row["feature"],
                "weight": value
            })

        if not valid:
            continue

        if not {
            "static",
            "encoder",
            "decoder",
            "attention"
        }.issubset(groups):

            continue

        if not all(
            98 <= sum(
                row["weight"]
                for row in values
            ) <= 102
            for values in groups.values()
        ):

            continue

        export = {
            "available": True,
            "scope": "validation_2020_2021",
            "model": "TFT_Full",
            "source": path.name,
            "groups": {
                name: sorted(
                    values,
                    key=lambda row: row["weight"],
                    reverse=True
                )[:5]
                for name, values in groups.items()
            }
        }

        break

    except (
        ValueError,
        KeyError,
        UnicodeDecodeError
    ):

        continue

DESTINATION.write_text(
    json.dumps(
        export,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

if export["available"]:

    print(
        "XAI export: PASS |",
        export["source"]
    )

else:

    print(
        "XAI aggregate not automatically identified."
    )

    print(
        "Frontend will display an unavailable notice."
    )

print("No synthetic explanatory weights generated.")
