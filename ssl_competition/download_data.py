from datasets import load_dataset
import os

print("="*60)
print("Downloading SSL Competition Dataset")
print("="*60)

dataset = load_dataset("tsbpp/fall2025_deeplearning")

save_path = "/scratch/yj3076/ssl_competition/data"
print(f"\nSaving to: {save_path}")

dataset.save_to_disk(save_path)

print("\n" + "="*60)
print("Download Complete!")
print("="*60)
print(f"Splits available: {list(dataset.keys())}")

for split_name in dataset.keys():
    print(f"{split_name}: {len(dataset[split_name])} examples")
