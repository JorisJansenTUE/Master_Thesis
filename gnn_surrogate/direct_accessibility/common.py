"""Lightweight provenance helpers (no routing dependencies on GPU nodes)."""
import hashlib,json
from pathlib import Path
VERSION='direct_accessibility_trial08_v1'
FIXED_FILES=('gnn_static/dual_nodes.csv.gz','gnn_static/dual_edge_index.npy','gnn_static/baseline_tt.npz','gnn_inputs/fixed_inputs.npz','gnn_inputs/input_metadata.json')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()
def read(path): return json.loads(Path(path).read_text())
def write(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); tmp.replace(path)
def fixed_hashes(data): return {p:sha(data/p) for p in FIXED_FILES}
