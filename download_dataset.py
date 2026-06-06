from datasets import load_dataset

ds = load_dataset("AliAsh/digikala_translated_small_5m")
ds.save_to_disk("digikala_offline")