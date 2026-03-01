import pandas as pd
import numpy as np
import random
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

np.random.seed(42)
random.seed(42)

num_orders = 3000

restaurant_types = {
    "QSR": 20,
    "Casual": 15,
    "Cloud": 25,
    "FineDining": 10
}

def demand_multiplier(hour):
    if 12 <= hour <= 14:
        return 2.0   # lunch peak
    elif 19 <= hour <= 22:
        return 2.5   # dinner peak
    elif 15 <= hour <= 18:
        return 1.3
    else:
        return 0.8

orders = []

for i in range(num_orders):

    order_time = random.randint(0, 1439)
    hour = order_time // 60

    r_type = random.choice(list(restaurant_types.keys()))
    capacity = restaurant_types[r_type]

    multiplier = demand_multiplier(hour)
    active_orders = int(np.random.poisson(8 * multiplier))

    rush_index = active_orders / capacity

    num_items = random.randint(1, 4)
    item_times = []

    for _ in range(num_items):
        complexity = random.choice(["simple", "medium", "complex"])
        if complexity == "simple":
            item_times.append(random.uniform(5,8))
        elif complexity == "medium":
            item_times.append(random.uniform(8,12))
        else:
            item_times.append(random.uniform(12,18))

    base_prep = sum(item_times)

    true_kpt = base_prep * (1 + 0.15 * max(rush_index - 1, 0))

    bias_type = random.choice(["correct", "late", "early"])
    if bias_type == "correct":
        merchant_marked_for = true_kpt
    elif bias_type == "late":
        merchant_marked_for = true_kpt + random.uniform(2,5)
    else:
        merchant_marked_for = max(true_kpt - random.uniform(2,4), 1)

    predicted_baseline = merchant_marked_for

    predicted_kpt2 = base_prep * (1 + 0.15 * max(rush_index - 1, 0))
    predicted_kpt2 += np.random.normal(0, 1)   # small realistic noise
    predicted_kpt2 = max(predicted_kpt2, 1)

    distance = random.uniform(1,8)
    travel_time = distance * random.uniform(3,6)

    true_eta = true_kpt + travel_time
    eta_baseline = predicted_baseline + travel_time
    eta_kpt2 = predicted_kpt2 + travel_time

    orders.append([
        r_type, hour, capacity, active_orders, rush_index,
        num_items, base_prep, true_kpt,
        predicted_baseline, predicted_kpt2,
        true_eta, eta_baseline, eta_kpt2
    ])

columns = [
    "restaurant_type", "hour", "capacity", "active_orders",
    "rush_index", "num_items", "base_prep",
    "true_kpt", "baseline_kpt", "kpt2_kpt",
    "true_eta", "baseline_eta", "kpt2_eta"
]

df = pd.DataFrame(orders, columns=columns)

# Compute MAE
mae_baseline = mean_absolute_error(df["true_eta"], df["baseline_eta"])
mae_kpt2 = mean_absolute_error(df["true_eta"], df["kpt2_eta"])
improvement = (mae_baseline - mae_kpt2) / mae_baseline * 100

print("MAE Baseline ETA:", round(mae_baseline,3))
print("MAE KPT 2.0 ETA:", round(mae_kpt2,3))
print("Improvement %:", round(improvement,2))

# Save CSV
df.to_csv("kpt_advanced_simulation_3000_orders.csv", index=False)

# ---------------- GRAPH 1 ----------------
plt.figure(figsize=(6,4))
plt.bar(["Baseline ETA", "KPT 2.0 ETA"], [mae_baseline, mae_kpt2])
plt.title("ETA Prediction Error (MAE) Comparison")
plt.ylabel("Mean Absolute Error (Minutes)")
plt.xlabel("Prediction System")
plt.ylim(0, max(mae_baseline + 0.5, 3))
plt.tight_layout()
plt.savefig("mae_comparison.png", dpi=300)
plt.close()

# ---------------- GRAPH 2 ----------------
plt.figure(figsize=(6,4))
plt.bar(["Improvement (%)"], [improvement])
plt.title("ETA Prediction Improvement")
plt.ylabel("Improvement Percentage")
plt.text(0, improvement + 1, f"{round(improvement,2)}%", ha='center')
plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("eta_improvement.png", dpi=300)
plt.close()

print("Graphs saved successfully.")