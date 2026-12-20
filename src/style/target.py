"""스타일 항 v2의 목표값 (Task #20, mydocs/tech/style_term_v2.md 3절).

    python -m src.style.target      → style/target20_{기사}.json

g_p = train′에서 ply ≥ 20이고 합법수가 2개 이상인 국면의 평균 [f̃(s, 기사의 수) − E_{π_베이스}[f̃(s,·)]]
d_p = g_p − 세 기사 g의 평균,  t_p(κ) = g_p + κ · d_p

분할의 train만 읽는다 (dev와 confirm은 읽지 않는다). 특성 캐시가 style/split20.json의 것인지 먼저 확인한다.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.players import PLAYERS
from src.style import fit, gap, split
from src.style import norm as style_norm
from src.style.features import FEATURES


def target_path(player: str, style_dir: Path = fit.STYLE_DIR) -> Path:
    return Path(style_dir) / f"target20_{player}.json"


def target(content: dict, kappa: float) -> np.ndarray:
    return np.array(content["gap"]) + kappa * np.array(content["contrast"])


def build(data_root: Path = split.OUT, norm_path: Path = style_norm.NORM_PATH,
          manifest: Path = split.MANIFEST) -> dict[str, dict]:
    expected = json.loads(Path(manifest).read_text(encoding="utf-8"))["players"]
    gaps, info = {}, {}
    for player in PLAYERS:
        folder = Path(data_root) / player
        digests = {}
        for name in split.CACHES:
            with np.load(folder / name) as cache:
                digests[name] = split.digest_arrays({key: cache[key] for key in cache.files})
            if digests[name] != expected[player]["sha256"][f"{player}/{name}"]:
                raise ValueError(f"{folder / name}: style/split20.json의 내용과 다르다")
        sample, hashes = fit.read_train(player, norm_path=norm_path, data_dir=folder)
        if hashes["train_jsonl"] != expected[player]["sha256"][f"{player}/train.jsonl"]:
            raise ValueError(f"{folder}/train.jsonl: style/split20.json의 내용과 다르다")
        study = fit.study_sample(sample)
        gaps[player] = gap.policy_gap(study.x[:, 1:], study.x[:, 0], study.offsets, study.target).mean(axis=0)
        info[player] = {"positions": study.num_positions, "share": study.num_positions / sample.num_positions,
                        "sha256": {"norm": hashes["norm"], "train_jsonl": hashes["train_jsonl"], "content": digests}}
    common = np.mean(list(gaps.values()), axis=0)
    return {player: {"player": player, "features": list(FEATURES), "split": "split20/train", "min_ply": fit.MIN_PLY,
                     "min_legal_moves": 2, "base": fit.BASE, "temperature": fit.TEMPERATURE,
                     "gap": g.tolist(), "common": common.tolist(), "contrast": (g - common).tolist(), **info[player]}
            for player, g in gaps.items()}


def main() -> None:
    for player, content in build().items():
        fit.write_json(target_path(player), content)
        print(player, "g", np.round(content["gap"], 4).tolist(), "d", np.round(content["contrast"], 4).tolist(),
              "t(1)", np.round(target(content, 1.0), 4).tolist(), f"국면 {content['positions']} ({content['share']:.3f})")


if __name__ == "__main__":
    main()
