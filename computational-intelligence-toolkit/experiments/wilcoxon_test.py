import json
import glob
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def load_results(folder):
    data = {}
    files = glob.glob(f"{folder}/*_run*.json")

    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            obj = json.load(fp)

        problem = obj["problem"]["name"]
        method = obj["result"]["method_used"]
        fitness = obj["result"]["best_fitness"]

        data.setdefault(problem, {}).setdefault(method, []).append(fitness)

    return data


# LLM runs
llm_data = load_results("outputs")

# Baseline runs
baseline_data = load_results("outputs/baselines")

rows = []

for problem in llm_data:
    for llm_method in llm_data[problem]:
        llm_vals = np.array(llm_data[problem][llm_method])

        if problem not in baseline_data:
            continue

        for base_method in baseline_data[problem]:
            base_vals = np.array(baseline_data[problem][base_method])

            if len(llm_vals) != len(base_vals):
                continue

            try:
                stat, p = wilcoxon(llm_vals, base_vals)
            except ValueError:
                p = None

            rows.append({
                "problem": problem,
                "llm_method": llm_method,
                "baseline_method": base_method,
                "p_value": p
            })

df = pd.DataFrame(rows)
print(df)