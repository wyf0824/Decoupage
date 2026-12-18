# Modified for Decoupage release packaging (2026-10-30); see NOTICE and docs/SOURCE_MANIFEST.json.
from dataclasses import dataclass
from typing import Literal
import re


@dataclass
class VisionShot:
    shot_id: int
    global_caption: str
    local_caption: str

    @property
    def formatted(self) -> str:
        parts = []
        if self.global_caption:
            parts.append(f"[VISION][global caption] {self.global_caption}")
        parts.append(f"[shot {self.shot_id}] {self.local_caption}")
        return " ".join(parts).strip()


@dataclass
class AudioSegment:
    start: float
    end: float
    kind: Literal["speech", "sound"]
    speaker_or_source: str | None
    text: str
    global_vision: str
    global_speech: str | None
    global_sound: str | None

    @property
    def formatted(self) -> str:
        parts = [f"{self.start:.1f}-{self.end:.1f}"]

        if self.global_vision:
            parts.append(f"[VISION][global caption] {self.global_vision}")

        if self.global_speech:
            parts.append(f"[SPEECH][global caption] {self.global_speech}")

        if self.global_sound:
            parts.append(f"[SOUND][global caption] {self.global_sound}")

        if self.speaker_or_source:
            parts.append(f"[{self.speaker_or_source}] {self.text}")
        else:
            parts.append(self.text)

        return " ".join(parts).strip()


@dataclass
class ParsedPrompt:
    global_vision: str
    global_speech: str | None
    global_sound: str | None
    vision_shots: list[VisionShot]
    audio_segments: list[AudioSegment]
    raw_prompt: str


def _append_text(base: str | None, text: str) -> str:
    text = text.strip()
    if not text:
        return base or ""
    return f"{base} {text}".strip() if base else text


def parse_prompt(prompt: str) -> ParsedPrompt:
    current_section: Literal["vision", "speech", "sound"] = "vision"
    current_shot_id: int | None = None

    global_vision = ""
    global_speech = ""
    global_sound = ""

    vision_shot_texts: dict[int, list[str]] = {}
    speech_segments_raw: list[tuple[float, float, str, str]] = []
    sound_segments_raw: list[tuple[float, float, str, str]] = []

    lines = prompt.strip().split("\n")

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith("[SPEECH]"):
            current_section = "speech"
            current_shot_id = None
            rest = line[len("[SPEECH]"):].strip()
            if rest:
                global_speech = _append_text(global_speech, rest)
            continue

        if line.startswith("[SOUND]"):
            current_section = "sound"
            current_shot_id = None
            rest = line[len("[SOUND]"):].strip()
            if rest:
                global_sound = _append_text(global_sound, rest)
            continue

        if line.startswith("[per shot caption]"):
            current_shot_id = None
            continue

        m_global = re.match(r"\[global caption\]\s*(.*)", line, flags=re.IGNORECASE)
        if m_global:
            content = m_global.group(1).strip()
            current_shot_id = None
            if content:
                if current_section == "vision":
                    global_vision = _append_text(global_vision, content)
                elif current_section == "speech":
                    global_speech = _append_text(global_speech, content)
                elif current_section == "sound":
                    global_sound = _append_text(global_sound, content)
            continue

        m_shot = re.match(r"\[shot (\d+)\]\s*(.*)", line, flags=re.IGNORECASE)
        if m_shot:
            current_shot_id = int(m_shot.group(1))
            content = m_shot.group(2).strip()
            if current_section == "vision" and content:
                vision_shot_texts.setdefault(current_shot_id, []).append(content)
            continue

        # 格式1: [start-end][speaker] text (带说话人)
        m_ts = re.match(r"\[(\d+\.?\d*)-(\d+\.?\d*)\]\[([^\]]+)\]\s*(.*)", line)
        if m_ts and current_section in ("speech", "sound"):
            start = float(m_ts.group(1))
            end = float(m_ts.group(2))
            speaker_or_source = m_ts.group(3).strip()
            text = m_ts.group(4).strip()

            if current_section == "speech":
                speech_segments_raw.append((start, end, speaker_or_source, text))
            else:
                sound_segments_raw.append((start, end, speaker_or_source, text))
            continue

        # 格式2: [start-end] text (不带说话人，如 "[03.4-10.6] None")
        m_ts_simple = re.match(r"\[(\d+\.?\d*)-(\d+\.?\d*)\]\s+(.+)", line)
        if m_ts_simple and current_section in ("speech", "sound"):
            start = float(m_ts_simple.group(1))
            end = float(m_ts_simple.group(2))
            text = m_ts_simple.group(3).strip()
            speaker_or_source = None  # 无说话人

            if current_section == "speech":
                speech_segments_raw.append((start, end, speaker_or_source, text))
            else:
                sound_segments_raw.append((start, end, speaker_or_source, text))
            continue

        if current_section == "vision":
            if current_shot_id is not None:
                vision_shot_texts.setdefault(current_shot_id, []).append(line)
            else:
                global_vision = _append_text(global_vision, line)
        elif current_section == "speech":
            global_speech = _append_text(global_speech, line)
        elif current_section == "sound":
            global_sound = _append_text(global_sound, line)

    shot_ids = sorted(vision_shot_texts.keys())
    if not shot_ids:
        shot_ids = [1]

    vision_shots: list[VisionShot] = []
    for shot_id in shot_ids:
        local_caption = " ".join(vision_shot_texts.get(shot_id, [])).strip()
        vision_shots.append(
            VisionShot(
                shot_id=shot_id,
                global_caption=global_vision.strip(),
                local_caption=local_caption,
            )
        )

    audio_segments: list[AudioSegment] = []

    for start, end, speaker, text in speech_segments_raw:
        audio_segments.append(
            AudioSegment(
                start=start,
                end=end,
                kind="speech",
                speaker_or_source=speaker,
                text=text,
                global_vision=global_vision.strip(),
                global_speech=global_speech.strip() or None,
                global_sound=global_sound.strip() or None,
            )
        )

    for start, end, source, text in sound_segments_raw:
        audio_segments.append(
            AudioSegment(
                start=start,
                end=end,
                kind="sound",
                speaker_or_source=source,
                text=text,
                global_vision=global_vision.strip(),
                global_speech=global_speech.strip() or None,
                global_sound=global_sound.strip() or None,
            )
        )

    audio_segments.sort(key=lambda x: (x.start, x.end, x.kind))

    return ParsedPrompt(
        global_vision=global_vision.strip(),
        global_speech=global_speech.strip() or None,
        global_sound=global_sound.strip() or None,
        vision_shots=vision_shots,
        audio_segments=audio_segments,
        raw_prompt=prompt,
    )


def format_vision_shots(prompt: str) -> dict[int, str]:
    parsed = parse_prompt(prompt)
    return {
        shot.shot_id: f"Shot {shot.shot_id}: {shot.formatted}"
        for shot in parsed.vision_shots
    }


def format_audio_segments(prompt: str) -> list[str]:
    parsed = parse_prompt(prompt)
    return [seg.formatted for seg in parsed.audio_segments]


if __name__ == "__main__":
    test_prompt = """[global caption] The scene features [character1], a man with short hair and stubble wearing a white tank top, and [character2], a young girl with short dark hair and a white headband. The locations include a cluttered kitchen and a room with a large wooden wardrobe. The lighting is soft and natural.
[per shot caption]
[shot 1] Close-up of [character1] in a kitchen, looking forward with an open mouth and a surprised expression.
[shot 2] Medium shot of [character2] in a room with a wooden wardrobe, wearing a floral robe and turning away from the camera to remove it.
[shot 3] Medium shot of [character2] wearing a white dress and red lipstick, spinning in circles before leaning forward and gazing toward the camera.
[shot 4] Medium shot of [character1] in the kitchen, looking down and then raising his gaze with a serious expression.

[SPEECH]
[global caption] [character1] has a low, slightly raspy male voice, while [character2] has a youthful and clear female voice.
[00.0-00.7][character2] Okay, who is it?
[01.0-01.5][character1] I don't know.
[01.8-02.3][character2] Okay.
[11.5-15.0][character2] character2 sings a birthday song.

[SOUND]
[global caption] low indoor room tone with persistent whimsical background music
"""

    print("=" * 80)
    print("Vision shots")
    print("=" * 80)
    vision = format_vision_shots(test_prompt)
    for _, text in vision.items():
        print(text)
        print()

    print("=" * 80)
    print("Audio segments")
    print("=" * 80)
    for text in format_audio_segments(test_prompt):
        print(text)
        print()
