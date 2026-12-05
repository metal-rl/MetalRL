"""Prepare a representative 4-bucket dataset + strictly disjoint held-out anti-regression split.

Buckets:
  1. `terminal`: multi-turn real local-sandbox Terminal-Bench tasks (file/config/log/python/csv/cli)
  2. `math`: real `openai/gsm8k` problems (train vs test split)
  3. `countdown`: real `Jiayi-Pan/Countdown-Tasks-3to4` problems (disjoint indices)
  4. `simple_cli`: easy single-step shell/arithmetic/format tasks (depth-efficiency anchor for T=1)

Outputs:
  data/looped_qwen4/train.jsonl
  data/looped_qwen4/eval_heldout.jsonl
  data/looped_qwen4/manifest.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset


def _extract_gsm8k_answer(raw: str) -> str:
    m = re.search(r"####\s*([^\n]+)", raw)
    if m:
        return m.group(1).strip().replace(",", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", raw)
    return nums[-1] if nums else raw.strip()


def _terminal_train_tasks() -> list[dict[str, Any]]:
    return [
        {
            "id": "tb_train_json_config",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "The file `config.json` in the current workspace has invalid JSON syntax and is "
                'missing the required key `"mode": "production"`. Fix `config.json` so it is '
                'valid JSON preserving existing keys (`port`, `workers`) and adding `"mode": "production"`.'
            ),
            "setup_script": (
                "cat <<'EOF' > config.json\n"
                "{\n"
                '  "port": 8080,\n'
                '  "workers": 4,\n'
                "}\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'config.json\')); '
                "assert d['port']==8080 and d['workers']==4 and d['mode']=='production'\""
            ),
        },
        {
            "id": "tb_train_log_error_count",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Inspect all `.log` files under `logs/`. Count the number of UNIQUE request IDs "
                "(formatted as `req=<id>`) that appear on lines containing `LEVEL=ERROR`, and "
                "write only that integer to `answer.txt`."
            ),
            "setup_script": (
                "mkdir -p logs/api logs/worker\n"
                "cat <<'EOF' > logs/api/app.log\n"
                "2026-01-01 LEVEL=INFO req=r1 ok\n"
                "2026-01-01 LEVEL=ERROR req=r2 timeout\n"
                "2026-01-01 LEVEL=ERROR req=r2 retry_failed\n"
                "2026-01-01 LEVEL=ERROR req=r5 bad_gateway\n"
                "EOF\n"
                "cat <<'EOF' > logs/worker/jobs.log\n"
                "2026-01-01 LEVEL=WARN req=r3 slow\n"
                "2026-01-01 LEVEL=ERROR req=r9 oom\n"
                "2026-01-01 LEVEL=ERROR req=r5 duplicate\n"
                "EOF\n"
            ),
            "verify_script": 'python3 -c "assert open(\'answer.txt\').read().strip()==\'3\'"',
        },
        {
            "id": "tb_train_python_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix the bug in `stats.py` so `moving_average(values, window)` returns a list of "
                "floats representing the sliding window mean for every complete window of size "
                "`window` (raising `ValueError` if `window <= 0`). Do not rename the function."
            ),
            "setup_script": (
                "cat <<'EOF' > stats.py\n"
                "def moving_average(values, window):\n"
                "    if window <= 0:\n"
                "        raise ValueError('window must be positive')\n"
                "    out = []\n"
                "    for i in range(len(values) - window):\n"
                "        out.append(sum(values[i : i + window]) / (window + 1))\n"
                "    return out\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import stats; '
                "assert stats.moving_average([2,4,6,8],2)==[3.0,5.0,7.0]; "
                "assert stats.moving_average([10],1)==[10.0]; "
                'assert stats.moving_average([1,2],3)==[]"'
            ),
        },
        {
            "id": "tb_train_csv_aggregate",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Read `sales.csv` (columns: `category,qty,price`) and write `summary.json` "
                "mapping each category to its total revenue (`sum(qty * price)`) as an integer."
            ),
            "setup_script": (
                "cat <<'EOF' > sales.csv\n"
                "category,qty,price\n"
                "books,2,15\n"
                "games,1,60\n"
                "books,3,10\n"
                "music,4,5\n"
                "games,2,25\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'summary.json\')); '
                "assert d=={'books':60,'games':110,'music':20}, d\""
            ),
        },
        {
            "id": "tb_train_env_to_json",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Parse `.env` (ignoring blank lines and lines starting with `#`) and write all "
                "key-value pairs as a JSON object into `env.json` (strip surrounding quotes if any)."
            ),
            "setup_script": (
                "cat <<'EOF' > .env\n"
                "# app config\n"
                "HOST=127.0.0.1\n"
                'PORT="9000"\n'
                "\n"
                "DEBUG=true\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'env.json\')); '
                "assert d=={'HOST':'127.0.0.1','PORT':'9000','DEBUG':'true'}, d\""
            ),
        },
        {
            "id": "tb_train_dedup_lines",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Read `items.txt`, strip leading/trailing whitespace, drop empty lines, "
                "deduplicate case-insensitively (converting all to lowercase), sort alphabetically, "
                "and write one item per line to `clean.txt`."
            ),
            "setup_script": (
                "cat <<'EOF' > items.txt\n"
                "  Banana \n"
                "apple\n"
                "\n"
                "APPLE\n"
                "Cherry\n"
                "banana\n"
                "EOF\n"
            ),
            "verify_script": (
                "python3 -c \"lines=open('clean.txt').read().strip().splitlines(); "
                "assert lines==['apple','banana','cherry'], lines\""
            ),
        },
        {
            "id": "tb_train_find_largest",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Find the `.dat` file with the largest byte size anywhere under `data/` and "
                "write only its basename (filename without directory) to `largest.txt`."
            ),
            "setup_script": (
                "mkdir -p data/a data/b\n"
                "python3 -c \"open('data/a/small.dat','wb').write(b'x'*100); "
                "open('data/b/big.dat','wb').write(b'x'*950); "
                "open('data/b/med.dat','wb').write(b'x'*400)\"\n"
            ),
            "verify_script": "python3 -c \"assert open('largest.txt').read().strip()=='big.dat'\"",
        },
        {
            "id": "tb_train_fix_cli_script",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `wordcount.py` so running `python3 wordcount.py input.txt` prints the total "
                "number of words (whitespace-separated) in the file as a single integer."
            ),
            "setup_script": (
                "cat <<'EOF' > input.txt\n"
                "apple silicon unified memory\n"
                "metal rlvr training\n"
                "EOF\n"
                "cat <<'EOF' > wordcount.py\n"
                "import sys\n"
                "text = open(sys.argv[1]).read()\n"
                "print(len(text.splitlines()))\n"
                "EOF\n"
            ),
            "verify_script": (
                "python3 -c \"import subprocess; "
                "out=subprocess.check_output(['python3','wordcount.py','input.txt'],text=True).strip(); "
                "assert out=='7', out\""
            ),
        },
        {
            "id": "tb_train_jsonl_filter",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Filter `events.jsonl` to keep only records where `status == 'ok'` and `latency_ms < 200`, "
                "and write the count of matching records to `ok_fast.txt`."
            ),
            "setup_script": (
                "cat <<'EOF' > events.jsonl\n"
                '{"id": 1, "status": "ok", "latency_ms": 120}\n'
                '{"id": 2, "status": "err", "latency_ms": 50}\n'
                '{"id": 3, "status": "ok", "latency_ms": 250}\n'
                '{"id": 4, "status": "ok", "latency_ms": 199}\n'
                '{"id": 5, "status": "ok", "latency_ms": 200}\n'
                "EOF\n"
            ),
            "verify_script": "python3 -c \"assert open('ok_fast.txt').read().strip()=='2'\"",
        },
        {
            "id": "tb_train_fix_fibonacci",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `fib.py` so `fib(n)` returns the n-th Fibonacci number (`fib(0)=0, fib(1)=1, fib(10)=55`) "
                "in O(n) time without recursion errors for `n=50`."
            ),
            "setup_script": (
                "cat <<'EOF' > fib.py\n"
                "def fib(n):\n"
                "    if n <= 1:\n"
                "        return 1\n"
                "    return fib(n-1) + fib(n-2)\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import fib; '
                "assert fib.fib(0)==0 and fib.fib(1)==1 and fib.fib(10)==55 and fib.fib(50)==12586269025\""
            ),
        },
    ]


def _terminal_heldout_tasks() -> list[dict[str, Any]]:
    """Strictly unseen Terminal-Bench tasks for held-out generalization & anti-regression eval."""
    return [
        {
            "id": "tb_eval_ini_to_json",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Convert `settings.ini` into `settings.json` as a nested JSON object "
                "`{section: {key: value}}`, converting integer strings (`8080`, `30`) to JSON ints."
            ),
            "setup_script": (
                "cat <<'EOF' > settings.ini\n"
                "[server]\n"
                "host = 0.0.0.0\n"
                "port = 8080\n"
                "\n"
                "[limits]\n"
                "timeout = 30\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'settings.json\')); '
                "assert d=={'server':{'host':'0.0.0.0','port':8080},'limits':{'timeout':30}}, d\""
            ),
        },
        {
            "id": "tb_eval_csv_join",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Join `users.csv` (`uid,name`) with `scores.csv` (`uid,score`) on `uid` and "
                "write `top_user.txt` containing only the `name` of the user with the highest total score."
            ),
            "setup_script": (
                "cat <<'EOF' > users.csv\n"
                "uid,name\n"
                "1,Alice\n"
                "2,Bob\n"
                "3,Carol\n"
                "EOF\n"
                "cat <<'EOF' > scores.csv\n"
                "uid,score\n"
                "1,40\n"
                "2,55\n"
                "1,35\n"
                "3,60\n"
                "EOF\n"
            ),
            "verify_script": "python3 -c \"assert open('top_user.txt').read().strip()=='Alice'\"",
        },
        {
            "id": "tb_eval_http_status_hist",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Parse `access.log` where each line ends with `status=<CODE>`. Write `codes.json` "
                "mapping each HTTP status code string (e.g. `\"200\"`) to its integer occurrence count."
            ),
            "setup_script": (
                "cat <<'EOF' > access.log\n"
                "GET /a status=200\n"
                "GET /b status=404\n"
                "POST /c status=200\n"
                "GET /d status=500\n"
                "GET /e status=200\n"
                "GET /f status=404\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; d=json.load(open(\'codes.json\')); '
                "assert d=={'200':3,'404':2,'500':1}, d\""
            ),
        },
        {
            "id": "tb_eval_fix_flatten_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `utils.py` so `flatten(nested)` recursively flattens arbitrarily nested lists "
                "into a single flat list while preserving order (e.g. `[1, [2, [3, 4]], 5] -> [1, 2, 3, 4, 5]`)."
            ),
            "setup_script": (
                "cat <<'EOF' > utils.py\n"
                "def flatten(nested):\n"
                "    out = []\n"
                "    for x in nested:\n"
                "        if isinstance(x, list):\n"
                "            out.extend(x)\n"
                "        else:\n"
                "            out.append(x)\n"
                "    return out\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import utils; '
                "assert utils.flatten([1,[2,[3,4]],5])==[1,2,3,4,5]; "
                'assert utils.flatten([[[]], 7])==[7]"'
            ),
        },
        {
            "id": "tb_eval_jsonl_dedup_sort",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Read `records.jsonl` (each line has `id` and `val`). Deduplicate by `id` keeping "
                "the LAST occurrence of each `id`, sort ascending by `id`, and write the result to `dedup.jsonl`."
            ),
            "setup_script": (
                "cat <<'EOF' > records.jsonl\n"
                '{"id": 3, "val": "old3"}\n'
                '{"id": 1, "val": "one"}\n'
                '{"id": 3, "val": "new3"}\n'
                '{"id": 2, "val": "two"}\n'
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import json; '
                "rows=[json.loads(l) for l in open('dedup.jsonl') if l.strip()]; "
                "assert rows==[{'id':1,'val':'one'},{'id':2,'val':'two'},{'id':3,'val':'new3'}], rows\""
            ),
        },
        {
            "id": "tb_eval_fix_parser_bug",
            "bucket": "terminal",
            "difficulty": "hard",
            "instruction": (
                "Fix `kv.py` so `parse_kv(s)` parses semicolon-separated `k=v` pairs (ignoring empty "
                "segments and trimming whitespace around keys/values) into a dict, preserving `=` inside values."
            ),
            "setup_script": (
                "cat <<'EOF' > kv.py\n"
                "def parse_kv(s):\n"
                "    res = {}\n"
                "    for part in s.split(','):\n"
                "        k, v = part.split('=')\n"
                "        res[k] = v\n"
                "    return res\n"
                "EOF\n"
            ),
            "verify_script": (
                'python3 -c "import kv; '
                "assert kv.parse_kv(' a = 1 ; b = x=y ; ')=={'a':'1','b':'x=y'}\""
            ),
        },
    ]


def _simple_cli_tasks() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Easy single-step tasks where T=1 already solves accurately (trains depth efficiency)."""
    train_pairs = [
        ("What is 14 + 29? Put only the integer inside <answer>...</answer>.", "43"),
        ("What is 85 - 37? Put only the integer inside <answer>...</answer>.", "48"),
        ("What is 12 * 11? Put only the integer inside <answer>...</answer>.", "132"),
        ("What is 144 / 12? Put only the integer inside <answer>...</answer>.", "12"),
        ("What is 9 * 8 + 5? Put only the integer inside <answer>...</answer>.", "77"),
        ("What POSIX command prints the current working directory? Put only the command name inside <answer>...</answer>.", "pwd"),
        ("What POSIX command creates a new directory? Put only the command name inside <answer>...</answer>.", "mkdir"),
        ("What POSIX command changes file permissions? Put only the command name inside <answer>...</answer>.", "chmod"),
        ("What git subcommand shows the working tree status (one word after `git`)? Put only the word inside <answer>...</answer>.", "status"),
        ("What HTTP status code means Not Found? Put only the 3-digit integer inside <answer>...</answer>.", "404"),
        ("What HTTP status code means OK? Put only the 3-digit integer inside <answer>...</answer>.", "200"),
        ("What is 2^8? Put only the integer inside <answer>...</answer>.", "256"),
        ("What is 2^10? Put only the integer inside <answer>...</answer>.", "1024"),
        ("In Python, what built-in function returns the length of a list? Put only the function name inside <answer>...</answer>.", "len"),
        ("What is the default SSH TCP port number? Put only the integer inside <answer>...</answer>.", "22"),
        ("What is the default HTTPS TCP port number? Put only the integer inside <answer>...</answer>.", "443"),
        ("What is 19 + 46? Put only the integer inside <answer>...</answer>.", "65"),
        ("What is 7 * 13? Put only the integer inside <answer>...</answer>.", "91"),
        ("What is 100 - 38? Put only the integer inside <answer>...</answer>.", "62"),
        ("What POSIX command removes a file? Put only the command name inside <answer>...</answer>.", "rm"),
    ]
    eval_pairs = [
        ("What is 27 + 36? Put only the integer inside <answer>...</answer>.", "63"),
        ("What is 93 - 45? Put only the integer inside <answer>...</answer>.", "48"),
        ("What is 15 * 6? Put only the integer inside <answer>...</answer>.", "90"),
        ("What is 2^7? Put only the integer inside <answer>...</answer>.", "128"),
        ("What HTTP status code means Internal Server Error? Put only the 3-digit integer inside <answer>...</answer>.", "500"),
        ("What POSIX command copies files? Put only the command name inside <answer>...</answer>.", "cp"),
        ("What POSIX command moves or renames files? Put only the command name inside <answer>...</answer>.", "mv"),
        ("What is the default HTTP TCP port number? Put only the integer inside <answer>...</answer>.", "80"),
    ]
    train = [
        {"id": f"simple_train_{i:02d}", "bucket": "simple_cli", "difficulty": "easy", "prompt": q, "answer": a}
        for i, (q, a) in enumerate(train_pairs)
    ]
    ev = [
        {"id": f"simple_eval_{i:02d}", "bucket": "simple_cli", "difficulty": "easy", "prompt": q, "answer": a}
        for i, (q, a) in enumerate(eval_pairs)
    ]
    return train, ev


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/looped_qwen4")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--math-train", type=int, default=40)
    parser.add_argument("--math-eval", type=int, default=12)
    parser.add_argument("--countdown-train", type=int, default=40)
    parser.add_argument("--countdown-eval", type=int, default=12)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # 1. Terminal-Bench (local sandbox)
    tb_train = _terminal_train_tasks()
    tb_eval = _terminal_heldout_tasks()

    # 2. GSM8K Math (official train vs test split)
    gsm_train_ds = load_dataset("openai/gsm8k", "main", split="train")
    gsm_test_ds = load_dataset("openai/gsm8k", "main", split="test")
    train_idx = rng.sample(range(len(gsm_train_ds)), args.math_train)
    eval_idx = rng.sample(range(len(gsm_test_ds)), args.math_eval)
    math_train = [
        {
            "id": f"math_train_{i:03d}",
            "bucket": "math",
            "difficulty": "medium",
            "prompt": (
                f"{gsm_train_ds[idx]['question']}\n\n"
                "Solve step by step and put only the final numeric answer inside <answer>...</answer>."
            ),
            "answer": _extract_gsm8k_answer(gsm_train_ds[idx]["answer"]),
        }
        for i, idx in enumerate(train_idx)
    ]
    math_eval = [
        {
            "id": f"math_eval_{i:03d}",
            "bucket": "math",
            "difficulty": "medium",
            "prompt": (
                f"{gsm_test_ds[idx]['question']}\n\n"
                "Solve step by step and put only the final numeric answer inside <answer>...</answer>."
            ),
            "answer": _extract_gsm8k_answer(gsm_test_ds[idx]["answer"]),
        }
        for i, idx in enumerate(eval_idx)
    ]

    # 3. Countdown (disjoint indices)
    cd_ds = load_dataset("Jiayi-Pan/Countdown-Tasks-3to4", split="train")
    cd_indices = rng.sample(range(len(cd_ds)), args.countdown_train + args.countdown_eval)
    cd_train_idx = cd_indices[: args.countdown_train]
    cd_eval_idx = cd_indices[args.countdown_train :]

    def _mk_cd(split_tag: str, i: int, idx: int) -> dict[str, Any]:
        row = cd_ds[idx]
        nums = [int(x) for x in row["nums"]]
        target = int(row["target"])
        return {
            "id": f"countdown_{split_tag}_{i:03d}",
            "bucket": "countdown",
            "difficulty": "hard",
            "nums": nums,
            "target": target,
            "prompt": (
                f"Using the numbers {nums}, create an arithmetic equation that equals {target}. "
                "You can use basic arithmetic operations (+, -, *, /) and parentheses, and each "
                "number must be used at most once. Put your final expression inside <answer>...</answer>."
            ),
        }

    cd_train = [_mk_cd("train", i, idx) for i, idx in enumerate(cd_train_idx)]
    cd_eval = [_mk_cd("eval", i, idx) for i, idx in enumerate(cd_eval_idx)]

    # 4. Simple CLI / easy tasks
    simple_train, simple_eval = _simple_cli_tasks()

    train_rows = tb_train + math_train + cd_train + simple_train
    eval_rows = tb_eval + math_eval + cd_eval + simple_eval

    # Strict anti-contamination check
    train_ids = {r["id"] for r in train_rows}
    eval_ids = {r["id"] for r in eval_rows}
    assert train_ids.isdisjoint(eval_ids), "ID overlap between train and held-out eval!"
    train_texts = {(r.get("prompt") or r.get("instruction")).strip().lower() for r in train_rows}
    eval_texts = {(r.get("prompt") or r.get("instruction")).strip().lower() for r in eval_rows}
    assert train_texts.isdisjoint(eval_texts), "Text overlap between train and held-out eval!"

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
        "seed": args.seed,
        "train_total": len(train_rows),
        "train_by_bucket": _counts(train_rows),
        "eval_total": len(eval_rows),
        "eval_by_bucket": _counts(eval_rows),
        "zero_overlap_verified": True,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
