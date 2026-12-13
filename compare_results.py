import json
from pathlib import Path
import matplotlib.pyplot as plt

RESULTS = Path("results")


def load_validation(run_name, max_step=None):
    records = []

    path = RESULTS / run_name / "metrics.jsonl"

    with open(path) as file:
        for line in file:
            record = json.loads(line)

            if record["event"] != "validation":
                continue

            if max_step is not None:
                if record["step"] > max_step:
                    continue

            records.append(record)

    return records


# Load the four experimental configurations
experiments = {
    "1M warmup": load_validation("warmup_1m_900m"),

    "5M warmup": load_validation("warmup_5m_900m_v2"),

    "10M baseline": (
        load_validation("pilot_baseline_v2")
        + load_validation("pilot_baseline_900m")
    ),

    "25M warmup": (
        load_validation("warmup_25m", max_step=1000)
        + load_validation("warmup_25m_900m")
    )
}


# Plot each experiment
plt.figure(figsize=(10, 6))

for name, records in experiments.items():
    tokens = [r["tokens"] / 1e6 for r in records]
    losses = [r["loss"] for r in records]

    plt.plot(tokens, losses, marker=".", label=name)

plt.axvline(299.8272, linestyle="--", alpha=0.4)

plt.xlabel("Training tokens (millions)")
plt.ylabel("Validation cross-entropy loss")
plt.title("Effect of warmup duration on validation loss")

plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(RESULTS / "warmup_comparison.png", dpi=300)
plt.savefig(RESULTS / "warmup_comparison.svg")

plt.show()

plt.figure(figsize=(8, 5))

warmups = [1, 5, 10, 25]

for step in [1830, 5493]:
    losses = []

    for records in experiments.values():
        loss = next(
            r["loss"] for r in records
            if r["step"] == step
        )

        losses.append(loss)

    label = "300M tokens" if step == 1830 else "900M tokens"

    plt.plot(warmups, losses, marker="o", label=label)

plt.xlabel("Warmup tokens (millions)")
plt.ylabel("Validation cross-entropy loss")
plt.title("Warmup duration sensitivity")

plt.xticks(warmups)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(RESULTS / "warmup_sensitivity.png", dpi=300)

plt.show()