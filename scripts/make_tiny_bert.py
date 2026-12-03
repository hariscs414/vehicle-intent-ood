"""python scripts/make_tiny_bert.py artifacts/tiny_bert   (offline smoke-test model; see vehicle_intent/tiny_bert.py)"""
import sys
sys.path.insert(0, "src")
from vehicle_intent.pipeline import clean_all, load_prepared
from vehicle_intent.tiny_bert import make_tiny_bert

sets = load_prepared()
print(make_tiny_bert(sys.argv[1] if len(sys.argv) > 1 else "artifacts/tiny_bert",
                     [t for k in sets for t in clean_all(sets[k]["text"])]))
