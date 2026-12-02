import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.pipeline.data import synthetic
from src.eval.run import pools

def test_pools_shuffled_shared_stream_and_label_guard():
    tr, _ = synthetic(n=60000)
    ref, cal, ev, atk = pools(tr, np.random.default_rng(0), 1000)
    assert cal is ev is atk and len(ref) >= 2000 and len(cal) >= 3000
    assert abs(ref.label.mean() - cal.label.mean()) < 0.03

def test_pools_reject_ordered_split_bias():
    tr, _ = synthetic(n=60000)
    tr = tr.sort_values("label").reset_index(drop=True)     # ordered file: positional split would be biased
    ref, cal, ev, atk = pools(tr, np.random.default_rng(0), 1000)   # shuffling must make this pass
    assert abs(ref.label.mean() - cal.label.mean()) < 0.03
