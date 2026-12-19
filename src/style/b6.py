"""B6 지문 점수 혼동 행렬의 판정 k (기준 문서 4.4절, 구현 계획서 단계 6).

    python -m src.style.b6                                                            (판정 k를 정한 곡선)
    python -m src.style.b6 --judge R4,R10,R6 --out runs/eval/task19/star/b6.json      (판정 k = 25, 10,000회)

모델 m이 국면 s에서 고른 수의 기사 q 점수 z_q(s) = w_q · (f̃(s, â_m) − E_{π_베이스}[f̃(s,·)])를 S_val(세 기사 val)
전체에서 계산한다. 묶음 k국면의 점수 합 Z_q가 가장 큰 기사로 묶음을 분류하고, 어댑터의 기사로 분류된 비율이 재현율이다.

k 곡선: k = 10, 25, 50, 100. 반복마다 S_val의 대국을 복원 추출하고, 뽑힌 국면(중복 포함)을 섞어 k개씩 나눈다
(남는 국면은 버린다). 2,000회, seed 0. 판정 k는 "세 α = 0 어댑터 모두 재현율 구간 폭 ≤ 0.1인 k 중 가장 큰 k"다
(기준 문서 4.4절 정정, 2026-12-13. 처음 기준 "가장 작은 k"는 폭이 k와 함께 줄어든다는 전제였으나 실제로는 커졌다).
없으면 판정 k를 정하지 않고 멈춘다 (결과를 보고하고 지시를 받는다).

입력: 덤프 `runs/gpu/dump/`(positions.npz, base.npz, {모델}.npz), 기사별 `features.npz`의 val 특성,
`style/norm.json`, `style/w_{기사}.json`. 덤프의 합법수 순서가 특성 캐시와 같은지 먼저 검사한다.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.eval import stats
from src.eval.metrics import segment_argmax
from src.model.actions import MOVE_TO_ACTION
from src.players import PLAYERS
from src.style import norm as style_norm
from src.style.features import FEATURES

ROOT = Path(__file__).resolve().parents[2]
DUMP_DIR = ROOT / "runs" / "gpu" / "dump"
STYLE_DIR = ROOT / "style"
OUT_PATH = STYLE_DIR / "b6_k.json"
ADAPTERS = {"tal": "R1", "karpov": "R8", "smyslov": "R2"}  # α = 0 어댑터 (기준 문서 8.1절)
KS = (10, 25, 50, 100)
N_BOOT = 2000
SEED = 0
MAX_WIDTH = 0.1
K = 25  # 판정 k (기준 문서 4.4절 정정, 2026-12-13)


@dataclass
class StyleDump:
    """S_val 덤프와 특성. 국면 N개(세 기사 val을 PLAYERS 순서로 이어 붙임), 합법수 M개."""

    player: np.ndarray  # [N] 기사 번호 (PLAYERS 순서)
    game: np.ndarray  # [N] 기사 안 game_id
    ply: np.ndarray  # [N]
    offsets: np.ndarray  # [N + 1]
    target: np.ndarray  # [N] 기사가 둔 수의 국면 안 번호
    features: np.ndarray  # [M, F] f̃
    log_pi: dict[str, np.ndarray]  # 모델 ID("base" 포함) → [M]

    def owner(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.target)), np.diff(self.offsets))

    def chosen(self, model: str) -> np.ndarray:
        """모델의 1순위 수의 f̃ [N, F]. 동률이면 앞 번호 (src.eval.metrics와 같다)."""
        return self.features[self.offsets[:-1] + segment_argmax(self.log_pi[model], self.offsets)]

    def expected(self, model: str) -> np.ndarray:
        """E_{π_모델}[f̃(s,·)] [N, F]."""
        p = np.exp(self.log_pi[model].astype(np.float64))
        return np.add.reduceat(p[:, None] * self.features, self.offsets[:-1], axis=0)

    def actual(self) -> np.ndarray:
        """기사가 실제로 둔 수의 f̃ [N, F]."""
        return self.features[self.offsets[:-1] + self.target]

    def games(self, select: np.ndarray | None = None) -> tuple[np.ndarray, int]:
        """국면별 대국 번호 (기사, game_id 정렬 순)와 대국 수."""
        select = np.ones(len(self.target), bool) if select is None else select
        keys = np.stack([self.player[select], self.game[select]], axis=1)
        unique, inverse = np.unique(keys, return_inverse=True, axis=0)
        return inverse.reshape(-1), len(unique)


def load(models: list[str], dump_dir: Path = DUMP_DIR, data_root: Path | None = None,
         norm_path: Path = style_norm.NORM_PATH) -> StyleDump:
    """덤프와 val 특성을 읽고 수 순서를 맞춘다. 개수·순서·기사의 수가 하나라도 다르면 오류."""
    data_root = Path(data_root) if data_root else ROOT / "data" / "processed"
    with np.load(Path(dump_dir) / "positions.npz") as positions:
        player, game, ply = positions["player"], positions["game"], positions["ply"]
        offsets, target = positions["offsets"].astype(np.int64), positions["target"].astype(np.int64)
    parts, actions = [], []
    for p, name in enumerate(PLAYERS):
        with np.load(data_root / name / "features.npz") as cache:
            f_offsets, f_actions, f = cache["val_offsets"], cache["val_actions"], cache["val_f"]
            config = json.loads(str(cache["config"]))
        if config["player"] != name or config.get("limit") or tuple(config["features"]) != FEATURES:
            raise ValueError(f"{name}: 전체 val을 {FEATURES}로 라벨링한 특성 파일이 아니다")
        rows = np.flatnonzero(player == p)
        if len(rows) != len(f_offsets) - 1 or (len(rows) and rows[0] + len(rows) != rows[-1] + 1):
            raise ValueError(f"{name}: 덤프의 국면 수나 위치가 특성 캐시와 다르다")
        if len(rows) and not np.array_equal(offsets[rows[0]:rows[-1] + 2] - offsets[rows[0]], f_offsets):
            raise ValueError(f"{name}: 덤프의 국면별 합법수 개수가 특성 캐시와 다르다")
        with open(data_root / name / "val.jsonl", encoding="utf-8") as lines:
            moves = np.array([MOVE_TO_ACTION[json.loads(line)["move"]] for line in lines])
        if not np.array_equal(f_actions[f_offsets[:-1] + target[rows]], moves):
            raise ValueError(f"{name}: 덤프의 기사 수 위치가 특성 캐시의 수 순서와 맞지 않는다")
        parts.append(f)
        actions.append(f_actions)
    if np.concatenate(parts).shape[0] != offsets[-1]:
        raise ValueError("덤프의 합법수 수가 특성 캐시 합계와 다르다")
    mu, sigma = style_norm.load(norm_path)
    log_pi = {}
    for model in ["base", *models]:
        with np.load(Path(dump_dir) / f"{model}.npz") as dump:
            log_pi[model] = dump["log_pi"]
        if len(log_pi[model]) != offsets[-1]:
            raise ValueError(f"{model}.npz의 합법수 수가 덤프와 다르다")
    return StyleDump(player, game, ply, offsets, target,
                     (np.concatenate(parts).astype(np.float64) - mu) / sigma, log_pi)


def load_fingerprints(style_dir: Path = STYLE_DIR) -> np.ndarray:
    """[3, F] PLAYERS 순서의 w_p."""
    rows = []
    for name in PLAYERS:
        fingerprint = json.loads((Path(style_dir) / f"w_{name}.json").read_text(encoding="utf-8"))
        if fingerprint["player"] != name or tuple(fingerprint["features"]) != FEATURES:
            raise ValueError(f"w_{name}.json이 {name}의 {FEATURES} 지문이 아니다")
        rows.append(fingerprint["w"])
    return np.array(rows, dtype=np.float64)


def scores(data: StyleDump, model: str, w: np.ndarray) -> np.ndarray:
    """z_q(s) [N, 3]: 모델 1순위 수의 특성에서 베이스 기대값을 빼고 기사 지문에 투영한다."""
    return (data.chosen(model) - data.expected("base")) @ w.T


def recall(z: np.ndarray, index: np.ndarray, k: int, own: int) -> float:
    """국면 index(순서대로)를 k개씩 묶어 분류했을 때 기사 own으로 분류된 묶음의 비율. 남는 국면은 버린다."""
    bundles = len(index) // k
    totals = z[index[:bundles * k]].reshape(bundles, k, -1).sum(axis=1)
    return float(np.mean(np.argmax(totals, axis=1) == own))


def confusion(z_by_model: dict[int, np.ndarray], index: np.ndarray, k: int) -> np.ndarray:
    """3×3 행렬: 행 어댑터의 기사, 열 분류된 기사 (묶음 비율)."""
    matrix = np.zeros((len(PLAYERS), len(PLAYERS)))
    bundles = len(index) // k
    for own, z in z_by_model.items():
        totals = z[index[:bundles * k]].reshape(bundles, k, -1).sum(axis=1)
        matrix[own] = np.bincount(np.argmax(totals, axis=1), minlength=len(PLAYERS)) / bundles
    return matrix


def k_curve(data: StyleDump, w: np.ndarray, adapters: dict[str, str] = ADAPTERS, ks=KS, n_boot: int = N_BOOT,
            seed: int = SEED) -> dict:
    """k마다 어댑터별 재현율 (원표본 값, 부트스트랩 평균, 구간, 폭)과 원표본 혼동 행렬."""
    names = list(PLAYERS)
    z = {names.index(player): scores(data, model, w) for player, model in adapters.items()}
    group, n_groups = data.games()
    members = [np.flatnonzero(group == g) for g in range(n_groups)]
    rng = np.random.default_rng(seed)
    point_order = rng.permutation(len(group))
    boot = np.empty((n_boot, len(ks), len(names)))
    for r in range(n_boot):
        drawn = rng.integers(0, n_groups, n_groups)
        index = rng.permutation(np.concatenate([members[g] for g in drawn]))
        for j, k in enumerate(ks):
            for own, values in z.items():
                boot[r, j, own] = recall(values, index, k, own)
    curve = {}
    for j, k in enumerate(ks):
        rows = {}
        for own, values in z.items():
            low, high = np.percentile(boot[:, j, own], [2.5, 97.5])
            rows[names[own]] = {"model": adapters[names[own]], "recall": recall(values, point_order, k, own),
                                "boot_mean": float(boot[:, j, own].mean()), "interval": [float(low), float(high)],
                                "width": float(high - low)}
        curve[str(k)] = {"bundles": len(group) // k, "adapters": rows,
                         "max_width": max(row["width"] for row in rows.values()),
                         "confusion": confusion(z, point_order, k).tolist()}
    return curve


def choose_k(curve: dict, max_width: float = MAX_WIDTH) -> int | None:
    """세 어댑터 모두 구간 폭 ≤ max_width인 k 중 가장 큰 k. 없으면 None."""
    passing = [int(k) for k, row in curve.items() if row["max_width"] <= max_width]
    return max(passing) if passing else None


def judge(data: StyleDump, w: np.ndarray, adapters: dict[str, str], k: int = K, n_boot: int = stats.N_BOOT) -> dict:
    """B6 판정 (4.4절): 세 어댑터 모두 재현율 구간 하한 > 1/3이면 통과, 하나라도 상한 < 1/3이면 실패.

    뽑기는 k 곡선과 같다 (층화 없음). 난수를 쓰는 순서가 k 목록과 관계없어 첫 2,000회는 곡선의 반복과 같다.
    """
    row = k_curve(data, w, adapters, ks=(k,), n_boot=n_boot)[str(k)]
    for item in row["adapters"].values():
        item["verdict"] = stats.verdict(stats.Interval(item["recall"], *item["interval"]), "above", 1 / 3)
    verdicts = [item["verdict"] for item in row["adapters"].values()]
    total = "통과" if all(v == "통과" for v in verdicts) else "실패" if "실패" in verdicts else "판정 보류"
    return {"k": k, "n_boot": n_boot, "seed": SEED, **row, "B6": total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dump", type=Path, default=DUMP_DIR)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument("--judge", default=None, help="판정할 어댑터 (탈,카르포프,스미슬로프 순)")
    args = parser.parse_args()

    if args.judge:
        if args.out == OUT_PATH:
            parser.error("--judge는 --out을 따로 준다 (style/b6_k.json을 덮어쓰지 않는다)")
        adapters = dict(zip(PLAYERS, args.judge.split(","), strict=True))
        result = judge(load(list(adapters.values()), args.dump), load_fingerprints(), adapters)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(result, ensure_ascii=False))
        return

    data = load(list(ADAPTERS.values()), args.dump)
    w = load_fingerprints()
    curve = k_curve(data, w)
    chosen = choose_k(curve)
    result = {"rule": f"세 어댑터 모두 재현율 95% 구간 폭 ≤ {MAX_WIDTH}인 k 중 가장 큰 k", "ks": list(KS),
              "n_boot": N_BOOT, "seed": SEED, "adapters": ADAPTERS, "positions": len(data.target),
              "games": data.games()[1], "w": w.tolist(), "curve": curve, "k": chosen}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    for k, row in curve.items():
        cells = ", ".join(f"{name} {v['recall']:.3f} [{v['interval'][0]:.3f}, {v['interval'][1]:.3f}]"
                          for name, v in row["adapters"].items())
        print(f"k={k} (묶음 {row['bundles']}): {cells}, 최대 폭 {row['max_width']:.3f}")
    print(f"판정 k: {chosen if chosen is not None else '없음 (멈추고 보고한다)'}")


if __name__ == "__main__":
    main()
