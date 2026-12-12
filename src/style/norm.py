"""특성 정규화 통계 (구현 계획서 task_m100_16_impl.md의 "정규화").

    python -m src.style.norm

f̃_k = (f_k − μ_k) / σ_k. μ와 σ는 세 기사 train의 합법수 전체에서 기사마다 같은 비중으로 잰다.

    μ  = 기사별 평균의 평균
    σ² = 기사별 E[(f − μ)²]의 평균 (μ는 위에서 구한 공통 값)

ply 조건은 없고 val은 읽지 않는다. 결과는 `style/norm.json` 하나이며 세 기사가 함께 쓴다.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from src.players import PLAYERS
from src.style.features import FEATURES

ROOT = Path(__file__).resolve().parents[2]
NORM_PATH = ROOT / "style" / "norm.json"
# 세 기사의 특성 파일에서 같아야 하는 라벨링 설정
SHARED_CONFIG = ("depth", "shallow", "features", "stockfish", "stockfish_sha256")


def features_path(player: str) -> Path:
    return ROOT / "data" / "processed" / player / "features.npz"


def read_train(path: Path) -> tuple[np.ndarray, dict]:
    """(train의 정규화 전 특성 [M, 4], 라벨링 설정). val 배열은 읽지 않는다."""
    with np.load(path) as data:
        f, config = data["train_f"], json.loads(str(data["config"]))
    if config.get("limit"):
        raise ValueError(f"{path}: 일부 국면만 라벨링한 시험용 파일이다 (limit={config['limit']})")
    if tuple(config["features"]) != FEATURES or f.ndim != 2 or f.shape[1] != len(FEATURES):
        raise ValueError(f"{path}: 특성 성분이 {FEATURES}와 다르다")
    if not len(f) or not np.isfinite(f).all():
        raise ValueError(f"{path}: 값이 없거나 유한하지 않은 값이 있다")
    return f.astype(np.float64), config


def statistics(per_player: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """기사별 [M_p, F] → (μ[F], σ[F]). 합법수 개수와 관계없이 기사마다 비중이 같다."""
    mu = np.mean([f.mean(axis=0) for f in per_player], axis=0)
    variance = np.mean([((f - mu) ** 2).mean(axis=0) for f in per_player], axis=0)
    if not (variance > 0).all():
        raise ValueError(f"σ = 0인 성분이 있다: {[FEATURES[k] for k in np.flatnonzero(variance <= 0)]}")
    return mu, np.sqrt(variance)


def build(paths: dict[str, Path]) -> dict:
    """기사별 features.npz 경로 → norm.json의 내용."""
    trains, players, configs = [], {}, []
    for player, path in paths.items():
        f, config = read_train(path)
        if config["player"] != player:
            raise ValueError(f"{path}: {player}가 아니라 {config['player']}의 특성이다")
        trains.append(f)
        configs.append(config)
        players[player] = {
            "train_moves": len(f), "mean": f.mean(axis=0).tolist(), "std": f.std(axis=0).tolist(),
            "features_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
    for key in SHARED_CONFIG:
        if any(config[key] != configs[0][key] for config in configs):
            raise ValueError(f"기사마다 라벨링 설정 {key}가 다르다")
    mu, sigma = statistics(trains)
    return {"features": list(FEATURES), "split": "train", "mu": mu.tolist(), "sigma": sigma.tolist(),
            "label": {key: configs[0][key] for key in SHARED_CONFIG}, "players": players}


def save(norm: dict, path: Path = NORM_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(norm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def load(path: Path = NORM_PATH) -> tuple[np.ndarray, np.ndarray]:
    """(μ, σ). 성분 순서가 코드와 다르면 거부한다."""
    norm = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(norm["features"]) != FEATURES:
        raise ValueError(f"{path}: 특성 성분이 {FEATURES}와 다르다")
    return np.array(norm["mu"], dtype=np.float64), np.array(norm["sigma"], dtype=np.float64)


def normalize(f: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """정규화 전 [..., F] → f̃ (float32)."""
    return ((np.asarray(f, dtype=np.float64) - mu) / sigma).astype(np.float32)


def main() -> None:
    norm = build({player: features_path(player) for player in PLAYERS})
    save(norm)
    print(f"{NORM_PATH}")
    for k, name in enumerate(FEATURES):
        each = ", ".join(f"{player} {s['mean'][k]:.4f}/{s['std'][k]:.4f}" for player, s in norm["players"].items())
        print(f"  {name}: μ {norm['mu'][k]:.4f}, σ {norm['sigma'][k]:.4f} (기사별 평균/표준편차: {each})")


if __name__ == "__main__":
    main()
