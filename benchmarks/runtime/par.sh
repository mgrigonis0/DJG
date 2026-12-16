for i in 1 2 3 4; do OMP_NUM_THREADS=1 ../venv/bin/python bench.py $1 "$2" 2>/dev/null | tail -1 & done; wait
