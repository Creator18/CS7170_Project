# Shared paths. Inputs are read (read-only) from the shared project folder CS7170_ROOT; everything is written under $Z.
S=${CS7170_ROOT:?set CS7170_ROOT to the shared project folder}
Z=/scratch/$USER/cs7170
PY=$S/envs/cs7170/bin/python
ITEMS=$S/runs/mc_v2/items.jsonl          # identical to project/repo/runs/mc_v2/items.jsonl
GRAPHS=$S/labels/recipes/graphs           # identical to project/repo/labels/recipes/graphs
export HF_HOME=$S/hf XDG_CACHE_HOME=$Z/cache HF_HUB_OFFLINE=1
