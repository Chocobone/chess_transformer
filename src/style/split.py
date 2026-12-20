"""스타일 항 v2의 데이터 분할 (Task #20, mydocs/tech/style_term_v2.md 3절).

    python -m src.style.split            # 만들고 style/split20.json과 대조한다
    python -m src.style.split --write    # style/split20.json을 새로 쓴다 (처음 한 번, 로컬)

기존 train의 대국을 기사마다 random.Random(20)으로 섞어 앞 5%를 confirm, 다음 5%를 dev, 나머지를 train′으로 둔다.
기존 val은 쓰지 않는다. q 캐시와 특성 캐시는 다시 계산하지 않고 국면 단위로 잘라 쓴다.

    data/split20/{기사}/          train.jsonl(train′), val.jsonl(dev), base_q_136M.npz, features.npz
    data/split20/confirm/{기사}/  val.jsonl(confirm), base_q_136M.npz, features.npz

confirm은 후속 이슈의 최종 판정 전까지 지표를 계산하지 않는다. 이 모듈은 만들고 해시만 낸다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

from src.players import PLAYERS

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "processed"
OUT = ROOT / "data" / "split20"
MANIFEST = ROOT / "style" / "split20.json"
SEED = 20
RATIO = 0.05
CACHES = {"base_q_136M.npz": ("q",), "features.npz": ("f",)}


def assign(game_ids: list[int], seed: int = SEED, ratio: float = RATIO) -> dict[str, set[int]]:
    games = sorted(set(game_ids))
    random.Random(seed).shuffle(games)
    n = round(len(games) * ratio)
    return {"confirm": set(games[:n]), "dev": set(games[n:2 * n]), "train": set(games[2 * n:])}


def take(offsets: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """국면 rows만 남긴 (새 offsets, 합법수 줄 번호)."""
    counts = np.diff(offsets)[rows]
    new = np.concatenate([[0], np.cumsum(counts)]).astype(offsets.dtype)
    return new, np.arange(new[-1]) + np.repeat(offsets[rows] - new[:-1], counts)


def cut_cache(path: Path, value: str, parts: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """원본 npz의 train에서 parts(새 이름 → 국면 번호)를 잘라낸 배열들. 설정은 그대로 옮긴다."""
    out = {}
    with np.load(path) as cache:
        offsets, actions, values = cache["train_offsets"], cache["train_actions"], cache[f"train_{value}"]
        for name, rows in parts.items():
            new, moves = take(offsets, rows)
            out |= {f"{name}_offsets": new, f"{name}_actions": actions[moves], f"{name}_{value}": values[moves]}
        for key in cache.files:
            if not key.startswith(("train_", "val_")):
                out[key] = cache[key]
    return out


def digest_arrays(arrays: dict[str, np.ndarray]) -> str:
    """배열 내용의 SHA-256. npz 파일의 바이트(압축, 시각)와 관계없다."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        value = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
        digest.update(value.tobytes())
    return digest.hexdigest()


def build_player(player: str, source: Path, out: Path) -> dict:
    folder = source / player
    lines = (folder / "train.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    game = np.array([r["game_id"] for r in records])
    groups = assign(game.tolist())
    rows = {name: np.flatnonzero(np.isin(game, sorted(ids))) for name, ids in groups.items()}
    if sum(len(r) for r in rows.values()) != len(records) or sum(len(g) for g in groups.values()) != len(set(game.tolist())):
        raise ValueError(f"{player}: 분할이 원래 train과 맞지 않는다")

    files = {}
    for target, parts in ((out / player, {"train": "train", "val": "dev"}), (out / "confirm" / player, {"val": "confirm"})):
        target.mkdir(parents=True, exist_ok=True)
        key = target.relative_to(out).as_posix()
        for name, group in parts.items():
            text = "".join(lines[i] + "\n" for i in rows[group])
            (target / f"{name}.jsonl").write_text(text, encoding="utf-8", newline="\n")
            files[f"{key}/{name}.jsonl"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        for cache, (value,) in CACHES.items():
            arrays = cut_cache(folder / cache, value, {name: rows[group] for name, group in parts.items()})
            np.savez(target / cache, **arrays)
            files[f"{key}/{cache}"] = digest_arrays(arrays)
    fens = {name: {records[i]["fen"].rsplit(" ", 2)[0] for i in r} for name, r in rows.items()}
    overlap = {name: float(np.mean([records[i]["fen"].rsplit(" ", 2)[0] in fens["train"] for i in rows[name]]))
               for name in ("dev", "confirm")}
    return {"games": {name: len(g) for name, g in groups.items()}, "positions": {name: len(r) for name, r in rows.items()},
            "fen_in_train": overlap, "sha256": files}


def build(source: Path = SOURCE, out: Path = OUT) -> dict:
    return {"seed": SEED, "ratio": RATIO, "players": {player: build_player(player, source, out) for player in PLAYERS}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", action="store_true", help="style/split20.json을 쓴다 (없으면 대조만 한다)")
    args = parser.parse_args()
    result = build()
    for player, info in result["players"].items():
        print(player, "대국", info["games"], "국면", info["positions"],
              "train′에도 있는 국면 비율", {k: round(v, 3) for k, v in info["fen_in_train"].items()})
    if args.write:
        MANIFEST.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"{MANIFEST} 기록")
        return 0
    if json.loads(MANIFEST.read_text(encoding="utf-8")) != result:
        print("오류: style/split20.json과 다르다", file=sys.stderr)
        return 1
    print("style/split20.json과 같다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
