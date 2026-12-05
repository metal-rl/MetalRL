"""Build v2 high-signal 4-bucket dataset + zero-contamination held-out eval split.

Upgrades over v1 based on M5 Ultra empirical findings:
  - Expands multi-turn sandboxed `terminal` bucket from 10 -> 24 diverse train tasks and
    6 -> 8 strictly unseen held-out tasks (where T=2/3 proved +22.3 pp over T=1 in v1!).
  - Replaces AIME 2025 #1-#8 warmup problems in held-out eval with the 10 hardest
    AIME 2025 Finals problems (AIME I #11-#15 + AIME II #11-#15).
  - Filters `DAPO-Math-17k` for longer, multi-constraint Olympiad problems (deduped against
    all 60 AIME 2024 + AIME 2025 problems) and cleans DAPO's trailing format boilerplate.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset
from prepare_looped_dataset import (
    _extract_gsm8k_answer,
    _simple_cli_tasks,
    _terminal_heldout_tasks,
    _terminal_train_tasks,
)


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _extract_dapo_problem(raw_prompt: Any) -> str:
    if isinstance(raw_prompt, list) and raw_prompt and isinstance(raw_prompt[0], dict):
        content = str(raw_prompt[0].get("content", ""))
    else:
        content = str(raw_prompt)
    marker = "where $Answer is the answer to the problem."
    if marker in content:
        content = content.split(marker, 1)[1].strip()
    content = re.sub(
        r'\s*Remember to put your answer on its own line after\s*["\']?Answer:?["\']?\.?\s*$',
        "",
        content,
        flags=re.IGNORECASE,
    )
    return content.strip()


def _extra_terminal_train_tasks() -> list[dict[str, Any]]:
    """14 additional multi-step debugging, algorithmic, and CLI data-wrangling tasks."""
    return [
        {
            "id": "tb_train_merge_intervals",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `intervals.py` so `merge_intervals(intervals)` merges all overlapping or "
                "touching closed intervals `[start, end]` and returns them sorted by start. "
                "Handle unsorted input, empty list, and single-point intervals."
            ),
            "setup_script": (
                "cat <<'EOF' > intervals.py\n"
                "def merge_intervals(intervals):\n"
                "    out = [intervals[0]]\n"
                "    for s, e in intervals[1:]:\n"
                "        if s < out[-1][1]:\n"
                "            out[-1][1] = e\n"
                "        else:\n"
                "            out.append([s, e])\n"
                "    return out\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import intervals as m; '
                "assert m.merge_intervals([])==[]; "
                "assert m.merge_intervals([[5,7],[1,4],[4,5],[10,12],[11,11]])==[[1,7],[10,12]]; "
                'assert m.merge_intervals([[1,10],[2,3],[4,5]])==[[1,10]]"'
            ),
        },
        {
            "id": "tb_train_toposort_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `dag.py` so `topo_order(nodes, edges)` returns a valid topological ordering "
                "of `nodes` given directed dependency edges `(u, v)` meaning `u` must come before `v`. "
                "When multiple nodes have indegree 0, pick the lexicographically smallest node first. "
                "Raise `ValueError` if a cycle exists."
            ),
            "setup_script": (
                "cat <<'EOF' > dag.py\n"
                "def topo_order(nodes, edges):\n"
                "    res = list(nodes)\n"
                "    for u, v in edges:\n"
                "        if res.index(u) > res.index(v):\n"
                "            res.remove(u)\n"
                "            res.insert(0, u)\n"
                "    return res\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import dag; '
                "assert dag.topo_order(['c','a','b','d'], [('b','a'),('c','a'),('a','d')])==['b','c','a','d']; "
                "ok=False\n"
                "try:\n"
                "    dag.topo_order(['x','y'], [('x','y'),('y','x')])\n"
                "except ValueError:\n"
                "    ok=True\n"
                'assert ok"'
            ),
        },
        {
            "id": "tb_train_lru_cache_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `lru.py` so `LRUCache(capacity)` implements an exact O(1) Least Recently Used cache "
                "with `get(key)` (returning `-1` if absent and marking `key` as recently used) and "
                "`put(key, value)` (updating existing key without exceeding capacity, evicting LRU key when full)."
            ),
            "setup_script": (
                "cat <<'EOF' > lru.py\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity):\n"
                "        self.cap = capacity\n"
                "        self.store = {}\n"
                "    def get(self, key):\n"
                "        return self.store.get(key, -1)\n"
                "    def put(self, key, value):\n"
                "        if len(self.store) >= self.cap:\n"
                "            first = next(iter(self.store))\n"
                "            del self.store[first]\n"
                "        self.store[key] = value\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "from lru import LRUCache; c=LRUCache(2); c.put(1,1); c.put(2,2); '
                "assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(1,10); c.put(4,4); "
                'assert c.get(3)==-1 and c.get(1)==10 and c.get(4)==4"'
            ),
        },
        {
            "id": "tb_train_log_p95_latency",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Read `metrics.log` (lines of `svc=<name> ms=<int> status=<int>`). Ignore lines where "
                "`status >= 500`. For each service, compute the integer floor nearest-rank P95 latency "
                "(index `math.ceil(0.95 * n) - 1` on sorted latencies) and write `{svc: p95}` to `p95.json`."
            ),
            "setup_script": (
                "cat <<'EOF' > metrics.log\n"
                "svc=auth ms=10 status=200\n"
                "svc=auth ms=20 status=200\n"
                "svc=auth ms=30 status=200\n"
                "svc=auth ms=40 status=200\n"
                "svc=auth ms=999 status=503\n"
                "svc=auth ms=50 status=200\n"
                "svc=pay ms=100 status=200\n"
                "svc=pay ms=120 status=201\n"
                "svc=pay ms=250 status=200\n"
                "svc=pay ms=800 status=500\n"
                "svc=pay ms=110 status=200\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'p95.json\')); '
                "assert d=={'auth':50,'pay':250}, d\""
            ),
        },
        {
            "id": "tb_train_sqlite_agg",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Query `shop.db` (SQLite database with tables `orders(id, cust_id, amount, cancelled)` "
                "and `customers(id, region)`). Compute total non-cancelled (`cancelled = 0`) spend per "
                "region as integers and write `{region: total}` to `region_totals.json`."
            ),
            "setup_script": (
                "python3 -c \"import sqlite3; con=sqlite3.connect('shop.db'); "
                "con.execute('CREATE TABLE customers(id INT, region TEXT)'); "
                "con.execute('CREATE TABLE orders(id INT, cust_id INT, amount INT, cancelled INT)'); "
                "con.executemany('INSERT INTO customers VALUES(?,?)', [(1,'APAC'),(2,'EU'),(3,'APAC')]); "
                "con.executemany('INSERT INTO orders VALUES(?,?,?,?)', "
                "[(1,1,100,0),(2,1,50,1),(3,2,80,0),(4,3,70,0),(5,2,40,0)]); con.commit()\"\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'region_totals.json\')); '
                "assert d=={'APAC':170,'EU':120}, d\""
            ),
        },
        {
            "id": "tb_train_bsearch_bounds",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `search.py` so `value_range(nums, target)` returns `[first_idx, last_idx]` of "
                "`target` in sorted list `nums`, or `[-1, -1]` if `target` is absent, in O(log n) time."
            ),
            "setup_script": (
                "cat <<'EOF' > search.py\n"
                "def value_range(nums, target):\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] < target:\n"
                "            lo = mid + 1\n"
                "        else:\n"
                "            hi = mid\n"
                "    return [lo, hi]\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import search as s; '
                "assert s.value_range([1,2,2,2,5], 2)==[1,3]; "
                "assert s.value_range([1,2,3], 4)==[-1,-1]; "
                "assert s.value_range([], 1)==[-1,-1]; "
                'assert s.value_range([7], 7)==[0,0]"'
            ),
        },
        {
            "id": "tb_train_nested_json_migrate",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Migrate all `*.json` files inside `configs/` in-place: if a file has top-level "
                "`\"timeout_sec\"`, replace it with `\"timeout_ms\": timeout_sec * 1000` (int), and "
                "ensure `\"version\": 2` is set while preserving all other nested keys untouched."
            ),
            "setup_script": (
                "mkdir -p configs\n"
                "cat <<'EOF' > configs/a.json\n"
                '{"name": "alpha", "timeout_sec": 3, "retry": {"max": 2}}\n'
                "EOF\n"
                "cat <<'EOF' > configs/b.json\n"
                '{"name": "beta", "timeout_ms": 500, "version": 1}\n'
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; '
                "a=json.load(open('configs/a.json')); b=json.load(open('configs/b.json')); "
                "assert a=={'name':'alpha','timeout_ms':3000,'retry':{'max':2},'version':2}, a; "
                "assert b=={'name':'beta','timeout_ms':500,'version':2}, b\""
            ),
        },
        {
            "id": "tb_train_expr_eval_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `calc.py` so `evaluate(expr)` accurately evaluates integer arithmetic expressions "
                "with `+`, `-`, `*`, integer floor-toward-zero division `/`, and nested parentheses "
                "without calling Python's `eval()` or `exec()` (handle whitespace and unary minus)."
            ),
            "setup_script": (
                "cat <<'EOF' > calc.py\n"
                "def evaluate(expr):\n"
                "    tokens = expr.split()\n"
                "    acc = int(tokens[0])\n"
                "    for i in range(1, len(tokens), 2):\n"
                "        op, val = tokens[i], int(tokens[i+1])\n"
                "        acc = acc + val if op == '+' else acc - val\n"
                "    return acc\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import calc; src=open(\'calc.py\').read(); '
                "assert 'eval(' not in src and 'exec(' not in src; "
                "assert calc.evaluate('2 + 3 * (4 - 1)')==11; "
                "assert calc.evaluate('(10 - 2) * (6 / 2) - 5')==19; "
                'assert calc.evaluate(\'-3 + 2 * (-4 + 7)\')==3"'
            ),
        },
        {
            "id": "tb_train_rate_limiter_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `limiter.py` so `SlidingWindowLimiter(limit, window_sec).allow(user, ts)` "
                "returns `True` iff the user has strictly fewer than `limit` ACCEPTED requests in "
                "the half-open window `(ts - window_sec, ts]` (and records `ts` only when allowed)."
            ),
            "setup_script": (
                "cat <<'EOF' > limiter.py\n"
                "class SlidingWindowLimiter:\n"
                "    def __init__(self, limit, window_sec):\n"
                "        self.limit = limit\n"
                "        self.win = window_sec\n"
                "        self.hits = {}\n"
                "    def allow(self, user, ts):\n"
                "        arr = self.hits.setdefault(user, [])\n"
                "        arr.append(ts)\n"
                "        return len(arr) <= self.limit\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "from limiter import SlidingWindowLimiter; l=SlidingWindowLimiter(2, 10); '
                "assert l.allow('u', 1) is True; assert l.allow('u', 5) is True; "
                "assert l.allow('u', 8) is False; assert l.allow('u', 11) is True; "
                'assert l.allow(\'u\', 14) is False; assert l.allow(\'u\', 15) is True"'
            ),
        },
        {
            "id": "tb_train_csv_pivot_clean",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Read `scores.csv` (`student,subject,score`). Some rows have blank `score` or extra "
                "whitespace; skip rows with missing scores. Write `report.json` mapping each trimmed "
                "student name to `{subject: round(mean_score, 2)}` across valid entries."
            ),
            "setup_script": (
                "cat <<'EOF' > scores.csv\n"
                "student,subject,score\n"
                " Alice , math , 90\n"
                "Alice,math,80\n"
                "Alice,phys,\n"
                "Bob,math,75\n"
                "Bob,phys,85\n"
                "Bob,phys,92\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'report.json\')); '
                "assert d=={'Alice':{'math':85.0},'Bob':{'math':75.0,'phys':88.5}}, d\""
            ),
        },
        {
            "id": "tb_train_broken_symlinks",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Inspect directory `links/`. Find all broken symbolic links (symlinks whose target does "
                "not exist), remove ONLY the broken symlinks (leave valid symlinks and regular files "
                "untouched), and write the sorted basenames of removed broken links to `removed.txt`."
            ),
            "setup_script": (
                "mkdir -p links\n"
                "echo ok > links/real.txt\n"
                "ln -s real.txt links/good_link\n"
                "ln -s missing_a.txt links/dead_b\n"
                "ln -s /nonexistent/file_xyz links/dead_a\n"
            ),
            "verify_script": (
                "python3 -c \"import os; "
                "assert os.path.exists('links/real.txt') and os.path.islink('links/good_link'); "
                "assert not os.path.lexists('links/dead_a') and not os.path.lexists('links/dead_b'); "
                "assert open('removed.txt').read().strip().splitlines()==['dead_a','dead_b']\""
            ),
        },
        {
            "id": "tb_train_md_table_json",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Parse the Markdown table inside `README.md` (ignoring prose lines above/below and the "
                "separator `|---|` row) and write a JSON array of objects to `table.json`, converting "
                "numeric cells (`params_b`, `vram_gb`) to floats/ints as appropriate."
            ),
            "setup_script": (
                "cat <<'EOF' > README.md\n"
                "# Models\n\n"
                "| model | params_b | vram_gb |\n"
                "| :--- | :---: | :---: |\n"
                "| Qwen4-35B | 35 | 71.5 |\n"
                "| Tiny-1B | 1 | 2.2 |\n\n"
                "End of doc.\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'table.json\')); '
                "assert d==[{'model':'Qwen4-35B','params_b':35,'vram_gb':71.5},"
                "{'model':'Tiny-1B','params_b':1,'vram_gb':2.2}], d\""
            ),
        },
        {
            "id": "tb_train_matrix_spiral_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `spiral.py` so `spiral_order(matrix)` returns all elements of an `m x n` matrix "
                "in clockwise spiral order. Handle rectangular matrices (`1 x n`, `m x 1`, `2 x 4`) and `[]`."
            ),
            "setup_script": (
                "cat <<'EOF' > spiral.py\n"
                "def spiral_order(matrix):\n"
                "    res = []\n"
                "    for row in matrix:\n"
                "        res.extend(row)\n"
                "    return res\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import spiral as s; '
                "assert s.spiral_order([])==[]; "
                "assert s.spiral_order([[1,2,3],[4,5,6],[7,8,9]])==[1,2,3,6,9,8,7,4,5]; "
                "assert s.spiral_order([[1,2,3,4],[5,6,7,8]])==[1,2,3,4,8,7,6,5]; "
                'assert s.spiral_order([[1],[2],[3]])==[1,2,3]"'
            ),
        },
        {
            "id": "tb_train_log_session_duration",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Read `sessions.log` (`ts_sec user event` where event is `LOGIN` or `LOGOUT`, unsorted). "
                "For each user, sum total logged-in seconds across matched LOGIN->LOGOUT pairs (ignoring "
                "unclosed LOGIN without a later LOGOUT) and write `{user: total_sec}` to `durations.json`."
            ),
            "setup_script": (
                "cat <<'EOF' > sessions.log\n"
                "130 alice LOGOUT\n"
                "100 alice LOGIN\n"
                "200 bob LOGIN\n"
                "260 bob LOGOUT\n"
                "300 alice LOGIN\n"
                "345 alice LOGOUT\n"
                "400 bob LOGIN\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'durations.json\')); '
                "assert d=={'alice':75,'bob':60}, d\""
            ),
        },
    ]


def _extra_terminal_heldout_tasks() -> list[dict[str, Any]]:
    """2 extra strictly unseen multi-step held-out terminal tasks (total 8 unseen)."""
    return [
        {
            "id": "tb_eval_version_sort",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Read semantic versions from `tags.txt` (one per line, e.g. `v1.10.2`, `v1.2.9`). "
                "Sort them in ascending numeric SemVer order `(major, minor, patch)` and write to `sorted_tags.txt`."
            ),
            "setup_script": (
                "cat <<'EOF' > tags.txt\n"
                "v1.10.0\n"
                "v1.2.11\n"
                "v0.9.5\n"
                "v1.2.3\n"
                "v2.0.0\n"
                "EOF\n"
            ),
            "verify_script": (
                "python3 -c \"lines=open('sorted_tags.txt').read().strip().splitlines(); "
                "assert lines==['v0.9.5','v1.2.3','v1.2.11','v1.10.0','v2.0.0'], lines\""
            ),
        },
        {
            "id": "tb_eval_fix_rle_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `rle.py` so `decode(s)` decodes multi-digit run-length encoded strings like "
                "`'a12b3c1'` -> `'aaaaaaaaaaaabbbc'` and `encode(s)` produces the exact inverse."
            ),
            "setup_script": (
                "cat <<'EOF' > rle.py\n"
                "def encode(s):\n"
                "    return ''.join(f'{c}1' for c in s)\n"
                "def decode(s):\n"
                "    return ''.join(s[i] * int(s[i+1]) for i in range(0, len(s), 2))\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import rle; '
                "assert rle.encode('aaabbbbbbbbbbbbcc')=='a3b12c2'; "
                "assert rle.decode('a3b12c2')=='aaabbbbbbbbbbbbcc'; "
                'assert rle.encode(\'\')==\'\' and rle.decode(\'\')==\'\'"'
            ),
        },
    ]


def _extra_simple_cli_train() -> list[dict[str, Any]]:
    extra = [
        ("What is 31 + 48? Put only the integer inside <answer>...</answer>.", "79"),
        ("What is 120 - 47? Put only the integer inside <answer>...</answer>.", "73"),
        ("What is 16 * 7? Put only the integer inside <answer>...</answer>.", "112"),
        ("What is 225 / 15? Put only the integer inside <answer>...</answer>.", "15"),
        ("What is 2^6? Put only the integer inside <answer>...</answer>.", "64"),
        ("What is 2^9? Put only the integer inside <answer>...</answer>.", "512"),
        ("What POSIX command lists files in a directory? Put only the command name inside <answer>...</answer>.", "ls"),
        ("What POSIX command prints text to stdout? Put only the command name inside <answer>...</answer>.", "echo"),
        ("What POSIX command concatenates and prints file contents? Put only the command name inside <answer>...</answer>.", "cat"),
        ("What POSIX command searches lines matching a pattern? Put only the command name inside <answer>...</answer>.", "grep"),
        ("What git subcommand creates a snapshot commit (one word after `git`)? Put only the word inside <answer>...</answer>.", "commit"),
        ("What git subcommand downloads changes from a remote without merging (one word after `git`)? Put only the word inside <answer>...</answer>.", "fetch"),
        ("What HTTP status code means Forbidden? Put only the 3-digit integer inside <answer>...</answer>.", "403"),
        ("What HTTP status code means Unauthorized? Put only the 3-digit integer inside <answer>...</answer>.", "401"),
        ("What is the default PostgreSQL TCP port number? Put only the integer inside <answer>...</answer>.", "5432"),
        ("What is the default Redis TCP port number? Put only the integer inside <answer>...</answer>.", "6379"),
        ("In Python, what keyword defines a function? Put only the keyword inside <answer>...</answer>.", "def"),
        ("In Python, what built-in function returns the largest item in an iterable? Put only the function name inside <answer>...</answer>.", "max"),
        ("What is 45 + 58? Put only the integer inside <answer>...</answer>.", "103"),
        ("What is 18 * 5? Put only the integer inside <answer>...</answer>.", "90"),
    ]
    return [
        {"id": f"simple_train_{20 + i:02d}", "bucket": "simple_cli", "difficulty": "easy", "prompt": q, "answer": a}
        for i, (q, a) in enumerate(extra)
    ]


_HARD_MATH_KW = re.compile(
    r"(remainder|divided by 1000|divided by|probability|expected|how many|number of|"
    r"subsets|permutations|grid|triangle|circle|tetrahedron|polynomial|divisors|prime|"
    r"sequence|maximum|minimum|largest|smallest|complex|roots)",
    re.IGNORECASE,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/adaptive_prod_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dapo-train", type=int, default=160)
    parser.add_argument("--countdown-train", type=int, default=40)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Load ALL AIME 2024 + AIME 2025 for strict contamination filtering + held-out AIME 2025 Finals eval
    aime24_ds = load_dataset("HuggingFaceH4/aime_2024", split="train")
    aime25_ds = load_dataset("math-ai/aime25", split="test")
    forbidden_snippets: set[str] = set()
    for row in list(aime24_ds) + list(aime25_ds):
        norm_p = _norm(str(row["problem"]))
        forbidden_snippets.add(norm_p[:80])
        forbidden_snippets.add(norm_p[-80:])

    # Held-out AIME 2025 Finals: AIME I #11-#15 (idx 10..14) + AIME II #11-#15 (idx 25..29)
    aime25_hard_indices = [10, 11, 12, 13, 14, 25, 26, 27, 28, 29]
    aime25_eval = [
        {
            "id": f"aime25_finals_{idx:02d}",
            "bucket": "aime25_finals",
            "difficulty": "hard",
            "prompt": (
                f"{aime25_ds[idx]['problem']}\n\n"
                "Solve carefully step by step and put only the final integer answer inside <answer>...</answer>."
            ),
            "answer": str(int(str(aime25_ds[idx]["answer"]).strip())),
        }
        for idx in aime25_hard_indices
    ]

    # Train: Hard-filtered DAPO-Math-17k (multi-constraint Olympiad problems, zero AIME 24/25 overlap)
    dapo_ds = load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train[:15000]")
    seen_dapo: set[str] = set()
    dapo_candidates: list[dict[str, Any]] = []
    for row in dapo_ds:
        prob = _extract_dapo_problem(row["prompt"])
        # Filter out trivial short warmup problems; keep complex multi-step Olympiad problems
        if len(prob) < 260 or len(prob) > 950:
            continue
        if not _HARD_MATH_KW.search(prob):
            continue
        np = _norm(prob)
        if np[:80] in forbidden_snippets or np[-80:] in forbidden_snippets:
            continue
        if np in seen_dapo:
            continue
        gt = str(row["reward_model"].get("ground_truth", "")).strip()
        if not re.fullmatch(r"-?\d+", gt):
            continue
        seen_dapo.add(np)
        dapo_candidates.append(
            {
                "bucket": "dapo_math_hard",
                "difficulty": "hard",
                "prompt": (
                    f"{prob}\n\n"
                    "Solve carefully step by step and put only the final integer answer inside <answer>...</answer>."
                ),
                "answer": str(int(gt)),
            }
        )
    rng.shuffle(dapo_candidates)
    dapo_train = [
        {"id": f"dapo_train_{i:03d}", **item} for i, item in enumerate(dapo_candidates[: args.dapo_train])
    ]

    # Countdown 4-number hard tasks (higher targets for genuine search complexity)
    cd_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train[:6000]")
    cd_4num = [r for r in cd_ds if len(r["nums"]) == 4 and int(r["target"]) >= 45]
    rng.shuffle(cd_4num)
    cd_train = [
        {
            "id": f"countdown_train_{i:03d}",
            "bucket": "countdown_hard",
            "difficulty": "hard",
            "nums": [int(x) for x in r["nums"]],
            "target": int(r["target"]),
            "prompt": (
                f"Using the numbers {[int(x) for x in r['nums']]}, create an arithmetic equation that equals {int(r['target'])}. "
                "You can use basic arithmetic operations (+, -, *, /) and parentheses, and each "
                "number must be used at most once. Put your final expression inside <answer>...</answer>."
            ),
        }
        for i, r in enumerate(cd_4num[: args.countdown_train])
    ]

    # GSM8K anti-regression held-out anchor (4 unseen test items)
    gsm_test = load_dataset("openai/gsm8k", "main", split="test")
    gsm_eval = [
        {
            "id": f"gsm8k_eval_{i:02d}",
            "bucket": "gsm8k",
            "difficulty": "medium",
            "prompt": (
                f"{gsm_test[i * 7]['question']}\n\n"
                "Solve step by step and put only the final numeric answer inside <answer>...</answer>."
            ),
            "answer": _extract_gsm8k_answer(gsm_test[i * 7]["answer"]),
        }
        for i in range(4)
    ]

    # Expanded Terminal-Bench train (24) & strictly unseen held-out eval (8)
    tb_train = _terminal_train_tasks() + _extra_terminal_train_tasks()
    tb_eval = _terminal_heldout_tasks() + _extra_terminal_heldout_tasks()

    # Simple CLI easy anchor: 40 train, 6 held-out eval
    s_train_base, s_eval_base = _simple_cli_tasks()
    simple_train = s_train_base + _extra_simple_cli_train()
    simple_eval = s_eval_base[:6]

    train_rows = dapo_train + tb_train + cd_train + simple_train
    eval_rows = aime25_eval + tb_eval + gsm_eval + simple_eval

    # Strict zero-overlap verification
    t_ids = {r["id"] for r in train_rows}
    e_ids = {r["id"] for r in eval_rows}
    assert t_ids.isdisjoint(e_ids), "ID overlap!"
    t_txt = {_norm(r.get("prompt") or r.get("instruction")) for r in train_rows}
    e_txt = {_norm(r.get("prompt") or r.get("instruction")) for r in eval_rows}
    assert t_txt.isdisjoint(e_txt), "Prompt text overlap!"

    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (out_dir / "eval_heldout.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )

    def _counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in rows:
            out[r["bucket"]] = out.get(r["bucket"], 0) + 1
        return out

    manifest = {
        "version": "v2",
        "seed": args.seed,
        "train_total": len(train_rows),
        "train_by_bucket": _counts(train_rows),
        "eval_total": len(eval_rows),
        "eval_by_bucket": _counts(eval_rows),
        "aime24_25_dedup_verified": True,
        "zero_overlap_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
