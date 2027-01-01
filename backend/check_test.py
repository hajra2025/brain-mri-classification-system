"""Poore test folder par model check karta hai. Use: python check_test.py "<test folder>" """
import re
import sys
from pathlib import Path

from app.config import CLASS_NAMES
from app.inference import model_service

CODES = {"gl": "glioma", "me": "meningioma", "no": "no_tumor", "pi": "pituitary"}

if len(sys.argv) != 2 or not Path(sys.argv[1]).is_dir():
    sys.exit("Test folder ka sahi path dein.")

print("Step 1: model load ho raha hai...", flush=True)
model_service.load()
if not model_service.loaded:
    sys.exit("Model load nahi hua.")

print("Step 2: images check ho rahi hain...", flush=True)
total = {name: 0 for name in CLASS_NAMES}
correct = {name: 0 for name in CLASS_NAMES}
for path in Path(sys.argv[1]).rglob("*"):
    match = re.search(r"_(gl|me|no|pi)_", path.name)
    if path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not match:
        continue
    actual = CODES[match.group(1)]
    scores = model_service.predict(path.read_bytes())
    total[actual] += 1
    correct[actual] += max(scores, key=scores.get) == actual
    if sum(total.values()) % 10 == 0:
        print(sum(total.values()), "images ho gayin...", flush=True)

if not sum(total.values()):
    sys.exit("Is folder mein BRISC test images nahi milin.")
print()
for name in CLASS_NAMES:
    if total[name]:
        print(f"{name:12} {correct[name]}/{total[name]} sahi")
print(f"\nAccuracy: {100 * sum(correct.values()) / sum(total.values()):.2f}%")
