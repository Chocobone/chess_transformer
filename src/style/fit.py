"""기사 지문 w_p 추정 (구현 계획서 task_m100_16_impl.md의 "w_p 추정").

    python -m src.style.fit

조건부 로지스틱 회귀로 기사의 수를 설명한다.

    P(a|s) ∝ exp(b · log π_베이스(a|s) + β · f̃(s,a)),   w_p = β / ‖β‖

- π_베이스는 136M q 캐시를 temperature 0.02로 만든 정책이다. b가 그 척도를 흡수해 "베이스 대비" 편향만 β에 남는다
- 표본: 자기 train 중 ply ≥ 20이고 합법수가 2개 이상인 국면. 전체 ply 추정은 보고만 한다
- 풀이: numpy 뉴턴법 (볼록 문제). 평균 기울기 노름 ≤ 1e-8이면 수렴, 10회 안에 수렴하지 않으면 오류
- 구간: 대국 단위 부트스트랩 1,000회 (seed 0), 매번 다시 적합. 보고용 구간이다
- **train만 읽는다.** `read_train`은 split 인자를 받지 않으며 val 배열과 val.jsonl을 열지 않는다

출력: `style/w_{기사}.json`, 기사 사이 비교 `style/w_compare.json`, 부트스트랩 값 `runs/style/fit_bootstrap.npz`.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.model.actions import MOVE_TO_ACTION
from src.players import PLAYERS
from src.style import norm as style_norm
from src.style.features import FEATURES

ROOT = Path(__file__).resolve().parents[2]
STYLE_DIR = ROOT / "style"
BOOTSTRAP_PATH = ROOT / "runs" / "style" / "fit_bootstrap.npz"
BASE = "136M"
TEMPERATURE = 0.02  # 학습 설정과 같다 (src/train/train.py)
MIN_PLY = 20
TOL = 1e-8
MAX_ITER = 10
BOOTSTRAP = 1000
SEED = 0
PARAMS = ("b",) + tuple(f"beta_{name}" for name in FEATURES)


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Sample:
    """국면 N개, 합법수 M개. x[:, 0] = log π_베이스, x[:, 1:] = f̃."""

    x: np.ndarray  # [M, 1 + F] float64
    offsets: np.ndarray  # [N + 1]
    target: np.ndarray  # [N] 국면 안에서 기사가 둔 수의 위치
    game: np.ndarray  # [N] 대국 번호
    ply: np.ndarray  # [N]

    @property
    def num_positions(self) -> int:
        return len(self.target)

    def select(self, keep: np.ndarray) -> "Sample":
        """국면 부분집합 (keep: bool[N] 또는 국면 번호)."""
        index = np.flatnonzero(keep) if keep.dtype == bool else np.asarray(keep)
        counts = np.diff(self.offsets)[index]
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        rows = np.arange(offsets[-1]) + np.repeat(self.offsets[index] - offsets[:-1], counts)
        return Sample(self.x[rows], offsets,
                      self.target[index], self.game[index], self.ply[index])


def log_policy(q: np.ndarray, offsets: np.ndarray, temperature: float = TEMPERATURE) -> np.ndarray:
    """국면별 log softmax(q / T), [M] float64."""
    z = q.astype(np.float64) / temperature
    starts = offsets[:-1]
    owner = np.repeat(np.arange(len(starts)), np.diff(offsets))
    z = z - np.maximum.reduceat(z, starts)[owner]
    return z - np.log(np.add.reduceat(np.exp(z), starts))[owner]


def read_train(player: str, base: str = BASE, norm_path: Path = style_norm.NORM_PATH,
               data_dir: Path | None = None) -> tuple[Sample, dict]:
    """기사의 train 전체를 Sample로 읽는다. val은 열지 않는다. (Sample, 입력 파일 SHA-256)."""
    folder = Path(data_dir) if data_dir else ROOT / "data" / "processed" / player
    q_path, f_path = folder / f"base_q_{base}.npz", folder / "features.npz"
    with np.load(q_path) as cache:
        offsets, actions, q = cache["train_offsets"], cache["train_actions"], cache["train_q"]
    with np.load(f_path) as cache:
        f_offsets, f_actions, f = cache["train_offsets"], cache["train_actions"], cache["train_f"]
        config = json.loads(str(cache["config"]))
    if config["player"] != player or config.get("limit"):
        raise ValueError(f"{f_path}: {player}의 전체 특성 파일이 아니다")
    if tuple(config["features"]) != FEATURES:
        raise ValueError(f"{f_path}: 특성 성분이 {FEATURES}와 다르다")
    if not (np.array_equal(offsets, f_offsets) and np.array_equal(actions, f_actions)):
        raise ValueError(f"{f_path}: 합법수 개수나 순서가 q 캐시와 다르다")

    records = []
    with open(folder / "train.jsonl", encoding="utf-8") as lines:
        for line in lines:
            record = json.loads(line)
            records.append((MOVE_TO_ACTION[record["move"]], record["game_id"], record["ply"]))
    if len(records) != len(offsets) - 1:
        raise ValueError(f"train.jsonl({len(records)})과 q 캐시({len(offsets) - 1})의 국면 수가 다르다")
    moves, game, ply = (np.array(column, dtype=np.int64) for column in zip(*records))

    owner = np.repeat(np.arange(len(moves)), np.diff(offsets))
    hit = actions.astype(np.int64) == moves[owner]
    if not np.array_equal(np.bincount(owner[hit], minlength=len(moves)), np.ones(len(moves), np.int64)):
        raise ValueError("기사가 둔 수가 합법수 목록에 정확히 한 번 있지 않은 국면이 있다")
    target = np.flatnonzero(hit) - offsets[:-1]

    mu, sigma = style_norm.load(norm_path)
    x = np.column_stack([log_policy(q, offsets), (f.astype(np.float64) - mu) / sigma])
    hashes = {"q_cache": sha256(q_path), "features": sha256(f_path), "norm": sha256(norm_path),
              "train_jsonl": sha256(folder / "train.jsonl")}
    return Sample(x, offsets.astype(np.int64), target, game, ply), hashes


def study_sample(sample: Sample, min_ply: int = MIN_PLY) -> Sample:
    """ply ≥ min_ply이고 합법수가 2개 이상인 국면."""
    return sample.select((sample.ply >= min_ply) & (np.diff(sample.offsets) >= 2))


def objective(theta: np.ndarray, sample: Sample, weight: np.ndarray | None = None
              ) -> tuple[float, np.ndarray, np.ndarray]:
    """가중 평균 음의 로그우도와 기울기, 헤시안. weight[N]은 국면별 가중치 (부트스트랩 횟수)."""
    x, offsets = sample.x, sample.offsets
    starts = offsets[:-1]
    owner = np.repeat(np.arange(len(starts)), np.diff(offsets))
    weight = np.ones(len(starts)) if weight is None else np.asarray(weight, dtype=np.float64)
    total = weight.sum()

    logit = x @ theta
    top = np.maximum.reduceat(logit, starts)
    e = np.exp(logit - top[owner])
    norm = np.add.reduceat(e, starts)
    p = e / norm[owner]
    chosen = starts + sample.target
    nll = np.log(norm) + top - logit[chosen]

    mean_x = np.add.reduceat(p[:, None] * x, starts)  # [N, D] E_p[x]
    grad = weight @ (mean_x - x[chosen]) / total
    pw = p * weight[owner]
    hess = (x.T @ (pw[:, None] * x) - (mean_x.T * weight) @ mean_x) / total
    return float(weight @ nll / total), grad, hess


def fit(sample: Sample, weight: np.ndarray | None = None, theta0: np.ndarray | None = None,
        tol: float = TOL, max_iter: int = MAX_ITER) -> tuple[np.ndarray, int]:
    """뉴턴법 (되돌림 선 탐색). (θ = [b, β...], 반복 횟수). max_iter 안에 수렴하지 않으면 오류."""
    theta = np.zeros(sample.x.shape[1]) if theta0 is None else np.array(theta0, dtype=np.float64)
    if theta0 is None:
        theta[0] = 1.0  # 베이스 정책 그대로에서 시작
    value, grad, hess = objective(theta, sample, weight)
    for iteration in range(1, max_iter + 1):
        step = np.linalg.solve(hess, grad)
        size = 1.0
        while True:
            candidate = theta - size * step
            new_value, new_grad, new_hess = objective(candidate, sample, weight)
            if new_value <= value + 1e-4 * size * -(grad @ step) or size < 1e-6:
                break
            # 최적점 근처에서는 값의 변화가 반올림 오차보다 작아 Armijo 조건을 판단할 수 없다.
            # 이때는 기울기 노름이 줄면 받아들인다 (거부하면 단계가 1e-6까지 줄어 수렴이 멈춘다)
            if abs(new_value - value) <= 1e-12 * max(1.0, abs(value)) \
                    and np.linalg.norm(new_grad) < np.linalg.norm(grad):
                break
            size /= 2
        theta, value, grad, hess = candidate, new_value, new_grad, new_hess
        if np.linalg.norm(grad) <= tol:
            return theta, iteration
    raise RuntimeError(f"뉴턴법이 {max_iter}회 안에 수렴하지 않았다 (기울기 노름 {np.linalg.norm(grad):.3e})")


def direction(theta: np.ndarray) -> np.ndarray:
    """θ → w = β / ‖β‖."""
    beta = np.asarray(theta)[..., 1:]
    return beta / np.linalg.norm(beta, axis=-1, keepdims=True)


def bootstrap(sample: Sample, theta_hat: np.ndarray, count: int = BOOTSTRAP,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """대국 단위 부트스트랩: 대국을 복원 추출하고 매번 다시 적합한다. [count, D]."""
    rng = np.random.default_rng(SEED) if rng is None else rng
    games, index = np.unique(sample.game, return_inverse=True)
    draws = np.empty((count, len(theta_hat)))
    for r in range(count):
        times = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games))
        weight = times[index].astype(np.float64)
        keep = weight > 0
        draws[r] = fit(sample.select(keep), weight[keep], theta0=theta_hat)[0]
    return draws


def percentile_interval(values: np.ndarray) -> list:
    low, high = np.percentile(values, [2.5, 97.5], axis=0)
    return np.stack([low, high], axis=-1).tolist()


def cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def order_gap(w: dict[str, np.ndarray]) -> np.ndarray:
    """G = d(탈, 스미슬로프) − max(d(탈, 카르포프), d(카르포프, 스미슬로프)), d = 1 − cos (기준 문서 4.5절)."""
    d = lambda one, two: 1 - cosine(w[one], w[two])  # noqa: E731
    return d("tal", "smyslov") - np.maximum(d("tal", "karpov"), d("karpov", "smyslov"))


def estimate(player: str, sample: Sample, hashes: dict, rng: np.random.Generator, count: int = BOOTSTRAP
             ) -> tuple[dict, np.ndarray]:
    """기사 하나의 w_{기사}.json 내용과 부트스트랩 θ [count, D]."""
    study = study_sample(sample)
    theta, iterations = fit(study)
    draws = bootstrap(study, theta, count, rng)
    everything = sample.select(np.diff(sample.offsets) >= 2)
    theta_all, _ = fit(everything)
    result = {
        "player": player, "features": list(FEATURES), "split": "train",
        "w": direction(theta).tolist(), "beta": theta[1:].tolist(), "b": float(theta[0]),
        "interval": {"w": percentile_interval(direction(draws)), "beta": percentile_interval(draws[:, 1:]),
                     "b": percentile_interval(draws[:, 0]), "level": 0.95, "method": "percentile"},
        "sample": {"min_ply": MIN_PLY, "min_legal_moves": 2, "positions": study.num_positions,
                   "games": int(len(np.unique(study.game))), "moves": int(len(study.x))},
        "fit": {"method": "newton", "tol": TOL, "iterations": iterations, "base": BASE, "temperature": TEMPERATURE},
        "bootstrap": {"count": count, "seed": SEED, "unit": "game"},
        "all_ply": {"w": direction(theta_all).tolist(), "beta": theta_all[1:].tolist(), "b": float(theta_all[0]),
                    "positions": everything.num_positions, "note": "보고용 (구간 없음)"},
        "sha256": hashes,
    }
    return result, draws


def compare(results: dict[str, dict], draws: dict[str, np.ndarray]) -> dict:
    """기사 사이 코사인 3쌍과 실제 지문의 순서 (기준 문서 4.5절 데이터 전제)."""
    names = list(PLAYERS)
    pairs = {}
    for i, one in enumerate(names):
        for two in names[i + 1:]:
            boot = cosine(direction(draws[one]), direction(draws[two]))
            pairs[f"{one}-{two}"] = {"cos": float(cosine(np.array(results[one]["w"]), np.array(results[two]["w"]))),
                                     "interval": percentile_interval(boot)}
    point = {name: np.array(results[name]["w"]) for name in names}
    gap = order_gap({name: direction(draws[name]) for name in names})
    return {"pairs": pairs,
            "order": {"statistic": "d(tal,smyslov) - max(d(tal,karpov), d(karpov,smyslov)), d = 1 - cos",
                      "G": float(order_gap(point)), "interval": percentile_interval(gap),
                      "predicted_order_holds": bool(order_gap(point) > 0)},
            "bootstrap": {"count": len(gap), "seed": SEED, "pairing": "같은 반복 번호끼리 (기사마다 독립 추출)"}}


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    results, draws = {}, {}
    streams = np.random.SeedSequence(SEED).spawn(len(PLAYERS))
    for (player, stream) in zip(PLAYERS, streams):
        sample, hashes = read_train(player)
        results[player], draws[player] = estimate(player, sample, hashes, np.random.default_rng(stream))
        write_json(STYLE_DIR / f"w_{player}.json", results[player])
        r = results[player]
        print(f"{player}: w {np.round(r['w'], 4).tolist()}, b {r['b']:.4f}, "
              f"국면 {r['sample']['positions']}, 대국 {r['sample']['games']}, 반복 {r['fit']['iterations']}")
    comparison = compare(results, draws)
    write_json(STYLE_DIR / "w_compare.json", comparison)
    BOOTSTRAP_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BOOTSTRAP_PATH, params=np.array(PARAMS), **draws)
    for pair, value in comparison["pairs"].items():
        print(f"cos {pair}: {value['cos']:.4f} {np.round(value['interval'], 4).tolist()}")
    order = comparison["order"]
    print(f"G {order['G']:.4f} {np.round(order['interval'], 4).tolist()}")


if __name__ == "__main__":
    main()
