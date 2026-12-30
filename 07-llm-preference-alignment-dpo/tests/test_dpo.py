import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dpo.data import parse_dialogue, to_preference

ROW = {"chosen": "\n\nHuman: What is 2+2?\n\nAssistant: It is 4.\n\nHuman: Thanks!\n\nAssistant: You're welcome.",
       "rejected": "\n\nHuman: What is 2+2?\n\nAssistant: It is 4.\n\nHuman: Thanks!\n\nAssistant: Whatever."}


def test_parse_dialogue_roles():
    m = parse_dialogue(ROW["chosen"])
    assert [x["role"] for x in m] == ["user", "assistant", "user", "assistant"]
    assert m[0]["content"] == "What is 2+2?" and m[-1]["content"] == "You're welcome."


def test_to_preference_shares_prompt():
    p = to_preference(ROW)
    assert len(p["prompt"]) == 3 and p["prompt"][-1]["content"] == "Thanks!"
    assert p["chosen"][0]["content"] == "You're welcome." and p["rejected"][0]["content"] == "Whatever."


def test_to_preference_rejects_bad_rows():
    assert to_preference({"chosen": ROW["chosen"], "rejected": "\n\nHuman: Hi\n\nAssistant: Hey"}) is None
    assert to_preference({"chosen": ROW["chosen"], "rejected": ROW["chosen"]}) is None


def test_dpo_smoke_run(tmp_path):
    r = subprocess.run([sys.executable, "train_dpo.py", "--smoke", "--out", str(tmp_path), "--batch-size", "2",
                        "--accum", "1"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-3000:]
    assert os.path.exists(os.path.join(tmp_path, "adapter", "adapter_config.json"))
    assert os.path.exists(os.path.join(tmp_path, "summary.json"))
