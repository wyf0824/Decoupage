"""CPU-only release contracts; these tests do not load a model or claim GPU QA."""
from pathlib import Path
import ast
import csv
import importlib.util
import json
import os
import re
import runpy
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
PIPES = ROOT / "packages/ltx-pipelines/src/ltx_pipelines"
VALIDATE = runpy.run_path(str(ROOT / "scripts/validate_inputs.py"))["validate"]


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text_prompt", "visible_speech_state_prompt", "shot_cut_frames"])
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize("duration", [15, 60])
def test_fictional_examples_are_valid(duration):
    assert VALIDATE(ROOT / f"examples/demo_{duration}s.csv", duration, "nullkv") == 1


@pytest.mark.parametrize("sample_id", ["../outside", "a/b", "..", "", "-bad"])
def test_reject_unsafe_output_names(tmp_path, sample_id):
    path = tmp_path / "bad.csv"
    write_csv(path, [{"id": sample_id, "text_prompt": "x"}])
    with pytest.raises(ValueError, match="safe filename"):
        VALIDATE(path, 15, "native")


def test_reject_duplicate_names_and_absent_state(tmp_path):
    path = tmp_path / "bad.csv"
    row = {"id": "same", "text_prompt": "x"}
    write_csv(path, [row, row])
    with pytest.raises(ValueError, match="Duplicate"):
        VALIDATE(path, 15, "native")
    write_csv(path, [row])
    with pytest.raises(ValueError, match="visible_speech_state_prompt"):
        VALIDATE(path, 15, "nullkv")


@pytest.mark.parametrize("cuts", ["160,80", "80,80", "-1", "241"])
def test_reject_invalid_shot_schedule(tmp_path, cuts):
    path = tmp_path / "bad.csv"
    write_csv(path, [{"id": "safe", "text_prompt": "x", "shot_cut_frames": cuts}])
    with pytest.raises(ValueError):
        VALIDATE(path, 15, "native")


def test_real_no_speech_transform_preserves_visual_sound_and_timing():
    source = PIPES / "tiv_multi_csv_v4_audio_dual_audio_latent_null.py"
    tree = ast.parse(source.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_counterfactual_no_speech_prompt")
    scope = {"re": re}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), scope)
    transform = scope[function.name]
    prompt = "[VISUAL]\n[global caption] Keep this scene.\n[SPEECH]\n[global caption] Two voices.\n[0.0-2.0][character1] Test words.\n[2.0-4.0] <NO SPEECH>\n[SOUND]\n[global caption] Keep this room tone.\n"
    result = transform(prompt)
    assert result.split("[SPEECH]", 1)[0] == prompt.split("[SPEECH]", 1)[0]
    assert result.split("[SOUND]", 1)[1] == prompt.split("[SOUND]", 1)[1]
    assert "[0.0-2.0] <NO SPEECH>" in result
    assert "Test words." not in result
    with pytest.raises(ValueError):
        transform("[VISUAL] No speech section")


@pytest.fixture
def mock_environment(tmp_path):
    model = tmp_path / "adapter.safetensors"
    model.touch()
    gemma = tmp_path / "gemma"
    gemma.mkdir()
    capture = tmp_path / "calls.jsonl"
    mock = tmp_path / "python-mock"
    mock.write_text(f"#!{sys.executable}\n" + '''import json, os, runpy, sys
if sys.argv[1].endswith("validate_inputs.py"):
    script = sys.argv.pop(1)
    sys.argv[0] = script
    runpy.run_path(script, run_name="__main__")
else:
    with open(os.environ["MOCK_CALLS"], "a") as handle:
        handle.write(json.dumps(sys.argv[1:]) + "\\n")
    if os.environ.get("MOCK_GENERATION_FAIL") and sys.argv[2] != "ltx_pipelines.decode_saved_video_latents":
        sys.exit(7)
''')
    mock.chmod(0o755)
    env = {**os.environ, "PYTHON_BIN": str(mock), "BASE_CHECKPOINT": str(model), "LORA_PATH": str(model), "GEMMA_ROOT": str(gemma), "MOCK_CALLS": str(capture), "PYTHONDONTWRITEBYTECODE": "1"}
    return env, capture


def defined_options(module):
    paths = [PIPES / (module.rsplit(".", 1)[1] + ".py"), PIPES / "utils/args.py"]
    options = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                options.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--"))
    return options


@pytest.mark.parametrize("duration,route", [(15, "native"), (15, "nullkv"), (60, "native"), (60, "nullkv")])
def test_launcher_passes_real_options_and_decodes_60s_after_generation(tmp_path, mock_environment, duration, route):
    env, capture = mock_environment
    env["ROUTE"] = route
    subprocess.run(["bash", str(ROOT / f"run_{duration}s.sh"), str(ROOT / f"examples/demo_{duration}s.csv"), str(tmp_path / "result")], env=env, check=True, capture_output=True)
    commands = [json.loads(line) for line in capture.read_text().splitlines()]
    assert len(commands) == (2 if duration == 60 else 1)
    generation = commands[0]
    assert generation[generation.index("--num-frames") + 1] == str(duration * 16 + 1)
    assert ("--visible-speech-a2v-null-kv-route" in generation) == (route == "nullkv")
    assert ("--save-latents-only" in generation) == (duration == 60)
    if duration == 60:
        assert commands[1][1] == "ltx_pipelines.decode_saved_video_latents"
    for command in commands:
        assert {value for value in command if value.startswith("--")} <= defined_options(command[1])


def test_60s_generation_failure_stops_before_vae(tmp_path, mock_environment):
    env, capture = mock_environment
    env["MOCK_GENERATION_FAIL"] = "1"
    result = subprocess.run(["bash", str(ROOT / "run_60s.sh"), str(ROOT / "examples/demo_60s.csv"), str(tmp_path / "result")], env=env, capture_output=True)
    assert result.returncode == 7
    assert len(capture.read_text().splitlines()) == 1


def test_existing_output_is_not_reused(tmp_path, mock_environment):
    env, capture = mock_environment
    result = subprocess.run(["bash", str(ROOT / "run_15s.sh"), str(ROOT / "examples/demo_15s.csv"), str(tmp_path)], env=env, capture_output=True)
    assert result.returncode != 0
    assert not capture.exists()


def test_local_imports_have_included_modules():
    roots = [ROOT / f"packages/{name}/src" for name in ["ltx-core", "ltx-pipelines", "ltx-trainer"]]
    for base in roots:
        for path in base.rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else ([node.module] if isinstance(node, ast.ImportFrom) and not node.level and node.module else [])
                for name in names:
                    if not name.startswith(("ltx_core", "ltx_pipelines", "ltx_trainer")):
                        continue
                    relative = Path(*name.split("."))
                    assert any((root / relative).is_dir() or (root / relative.with_suffix(".py")).is_file() for root in roots), (path, name)


def test_configs_are_safe_yaml_and_have_portable_paths():
    yaml = pytest.importorskip("yaml")
    for duration in [15, 60]:
        text = (ROOT / f"configs/train_{duration}s.yaml").read_text()
        config = yaml.safe_load(text)
        assert config["lora"]["rank"] == 32
        assert config["model"]["model_path"].startswith("checkpoints/")
        assert not Path(config["model"]["model_path"]).is_absolute()
        assert not Path(config["data"]["preprocessed_data_root"]).is_absolute()
        assert "!!python/tuple" not in text
