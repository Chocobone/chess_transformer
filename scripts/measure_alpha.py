"""스타일 항 가중치 a₁·a₂를 학습 시작 시점의 기울기 크기 비로 정한다 (기준 문서 6.2절, Task #16 단계 6).

    python scripts/measure_alpha.py --out runs/gpu/alpha/alpha.json

기사마다 136M 베이스에 새 LoRA를 붙이고(학습과 같은 설정, seed 1), 그 기사 train에서 32국면 배치 50개를 뽑아
(seed 1, 학습 순서와 같은 샘플러) 배치마다 ‖∇L_imit‖와 ‖∇L_style‖를 따로 잰다.

    α_p(r) = r · mean‖∇L_imit‖ / mean‖∇L_style‖,   r = 0.3 (a₁), 1.0 (a₂)
    a_r = 세 기사 α_p(r)의 중앙값 (α는 세 기사가 공유한다)

- 기울기는 LoRA 파라미터 전체의 L2 노름이다. 새 LoRA는 B = 0이라 A의 기울기는 0이고, 값은 B에서 나온다
- L_imit은 학습과 같은 교차엔트로피(γ = 0), L_style은 −Σ π · w_p · f̃ (`src/train/losses.py`)
- 배치는 합법수 `--max-moves-per-forward`개 이하 묶음으로 나눠 누적한다. 결과는 한 번에 역전파한 것과 같다
- 정밀도는 학습과 같다 (CUDA면 bfloat16 autocast, `--no-amp`로 끈다)
- 입력: 기사별 q 캐시·특성 캐시, `style/norm.json`, `style/w_{기사}.json` (`src.train.train.style_inputs`로 확인)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import BatchSampler, RandomSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import Batch, PositionDataset, collate_fn, player_dir, split_by_moves  # noqa: E402
from src.model.lora import ATTENTION_TARGETS, inject_lora  # noqa: E402
from src.model.transformer import load_base  # noqa: E402
from src.players import PLAYERS  # noqa: E402
from src.train.losses import imitation_loss, style_loss  # noqa: E402
from src.train.policy import pad_by_owner, policy_from_q  # noqa: E402
from src.train.train import seed_everything, style_inputs  # noqa: E402

RATIOS = {"a1": 0.3, "a2": 1.0}  # 기준 문서 6.2절


def batch_gradient_norms(model: torch.nn.Module, parameters: list[torch.Tensor], batch: Batch, w_p: torch.Tensor,
                         temperature: float, max_moves: int, amp: bool) -> dict[str, float]:
    """배치 하나의 ‖∇L_imit‖, ‖∇L_style‖와 두 손실 값. 두 항을 따로 역전파한다."""
    device = parameters[0].device
    result = {}
    for term in ("imitation", "style"):
        model.zero_grad(set_to_none=True)
        value = 0.0
        for chunk in split_by_moves(batch, max_moves):
            chunk = chunk.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                q = model.win_prob(chunk.tokens)
            log_pi, mask = policy_from_q(q, chunk.owner, temperature)
            if term == "imitation":
                loss = imitation_loss(log_pi, chunk.target_idx)
            else:
                features, _ = pad_by_owner(chunk.features.float(), chunk.owner)
                loss = style_loss(log_pi, features, w_p.to(features.device), mask)
            weight = chunk.num_positions / batch.num_positions
            (loss * weight).backward()
            value += loss.item() * weight
        norm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in parameters if p.grad is not None))
        result[f"{term}_grad_norm"] = float(norm)
        result[f"{term}_loss"] = value
    model.zero_grad(set_to_none=True)
    return result


def measure_player(player: str, args: argparse.Namespace) -> dict:
    """기사 하나의 배치별 기울기 노름과 평균, α_p(r)."""
    data_dir = Path(args.data_root) / player if args.data_root else player_dir(player)
    inputs, w_p, hashes = style_inputs(player, data_dir, args.style_dir)
    seed_everything(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    model = load_base(args.base, device)
    parameters = inject_lora(model, args.rank, args.lora_alpha, 0.0, tuple(ATTENTION_TARGETS))
    model.train()

    dataset = PositionDataset(data_dir, "train", args.base, inputs)
    generator = torch.Generator().manual_seed(args.seed)
    sampler = BatchSampler(RandomSampler(dataset, generator=generator), args.batch_positions, drop_last=False)
    w = torch.tensor(w_p, dtype=torch.float32)
    rows, start = [], time.time()
    for number, indices in enumerate(sampler):
        if number >= args.batches:
            break
        batch = collate_fn([dataset[i] for i in indices])
        rows.append({"batch": number, "positions": batch.num_positions, "moves": batch.num_moves,
                     **batch_gradient_norms(model, parameters, batch, w, args.temperature,
                                            args.max_moves_per_forward, amp)})
    imit = float(np.mean([row["imitation_grad_norm"] for row in rows]))
    style = float(np.mean([row["style_grad_norm"] for row in rows]))
    return {"player": player, "w_p": list(w_p), "style_sha256": hashes, "batches": len(rows),
            "imitation_grad_norm_mean": imit, "style_grad_norm_mean": style,
            "alpha": {name: r * imit / style for name, r in RATIOS.items()},
            "seconds": time.time() - start, "rows": rows}


def summarize(players: dict[str, dict]) -> dict[str, float]:
    """세 기사 α_p(r)의 중앙값."""
    return {name: float(np.median([result["alpha"][name] for result in players.values()])) for name in RATIOS}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--players", nargs="+", default=list(PLAYERS), choices=list(PLAYERS))
    parser.add_argument("--base", default="base_model/136M.pt")
    parser.add_argument("--data-root", type=Path, default=None, help="기본값: data/processed")
    parser.add_argument("--style-dir", type=Path, default=None, help="기본값: style/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--batch-positions", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32)
    parser.add_argument("--temperature", type=float, default=0.02)
    parser.add_argument("--max-moves-per-forward", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--no-amp", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    players = {}
    for player in args.players:
        players[player] = measure_player(player, args)
        r = players[player]
        print(f"{player}: ‖∇L_imit‖ {r['imitation_grad_norm_mean']:.6g}, ‖∇L_style‖ {r['style_grad_norm_mean']:.6g}, "
              f"α(0.3) {r['alpha']['a1']:.6g}, α(1.0) {r['alpha']['a2']:.6g}, {r['seconds']:.0f}초", flush=True)
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    result = {"ratios": RATIOS, "settings": settings, "players": players,
              "median": summarize(players) if len(players) == len(PLAYERS) else None,
              "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu", "torch": torch.__version__}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    if result["median"]:
        print(f"a₁ = {result['median']['a1']:.6g}, a₂ = {result['median']['a2']:.6g} (세 기사 중앙값)")


if __name__ == "__main__":
    main()
