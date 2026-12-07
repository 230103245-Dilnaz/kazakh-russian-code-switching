"""Shared fixtures.

The fixture corpus below is SYNTHETIC: random sequences of common Kazakh and Russian
words, generated only to exercise the code paths. It is never written to results/ and
its scores say nothing about the research question.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
SRC = PROJECT / "src"
sys.path.insert(0, str(SRC))

KK = ("рахмет керемет жақсы өте бәрі қазақ тілі бүгін біз сіз олар мен сен "
      "үшін керек болады қандай неге қалай әже бала ауыл тамақ жол көп аз").split()
KK_PLAIN = "рахмет керемет жаксы бари казак тили бугин биз сиз олар керек болады кандай".split()
RU = ("спасибо очень хорошо видео просто класс сегодня мы вы они когда почему "
      "который можно нужно было будет красиво интересно смотрю жду новых").split()


def make_synthetic_corpus(n=360, n_videos=18, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        kind = rng.choice(["KAZ", "RUS", "MIXED"], p=[0.4, 0.4, 0.2])
        length = int(rng.integers(3, 14))
        if kind == "KAZ":
            words = list(rng.choice(KK + KK_PLAIN, length))
        elif kind == "RUS":
            words = list(rng.choice(RU, length))
        else:
            words = [rng.choice(KK) if (j // int(rng.integers(1, 4))) % 2 == 0 else rng.choice(RU)
                     for j in range(length)]
        langs = ["K" if w in KK or w in KK_PLAIN else "R" for w in words]
        n_sw = sum(a != b for a, b in zip(langs, langs[1:]))
        is_cs = kind == "MIXED" and n_sw > 0
        dens = n_sw / length
        rows.append({
            "comment_id": f"synthetic_{i:04d}",
            "video_id": f"vid_{i % n_videos:02d}",
            "channel_name": f"channel_{i % 6}",
            "comment_text_clean": " ".join(words).capitalize() + rng.choice(["", "!", " [URL]", ")"]),
            "final_code_switch": "YES" if is_cs else "NO",
            "final_language_label": "MIXED" if is_cs else ("KAZ" if kind == "KAZ" else "RUS"),
            "final_num_switches": n_sw if is_cs else 0,
            "word_count": length,
            "density_group": (np.nan if not is_cs else "LOW" if dens < 0.2 else "MEDIUM" if dens < 0.4 else "HIGH"),
            "annotation_confidence": rng.choice(["HIGH", "MEDIUM", "LOW"]),
        })
    df = pd.DataFrame(rows)
    flip = rng.random(len(df)) < 0.08                      # label noise so that errors exist
    df.loc[flip, "final_code_switch"] = df.loc[flip, "final_code_switch"].map({"YES": "NO", "NO": "YES"})
    df.loc[flip & (df.final_code_switch == "YES"), "density_group"] = "LOW"
    df.loc[df.index[:6], "final_code_switch"] = "UNCLEAR"   # like the real file: removed by load_dataset
    return df


@pytest.fixture(scope="session")
def synthetic_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic") / "df_with_density.csv"
    make_synthetic_corpus().to_csv(path, index=False)
    return path


@pytest.fixture(scope="session")
def trained_model(tmp_path_factory, synthetic_csv):
    import evaluation as ev
    from cs_detector import CodeSwitchDetector

    df = ev.load_dataset(synthetic_csv)
    det = CodeSwitchDetector().fit(df.comment_text_clean.tolist(), df.y.to_numpy(), df.final_language_label.tolist())
    path = tmp_path_factory.mktemp("model") / "cs_detector.joblib"
    det.save(path)
    return path
