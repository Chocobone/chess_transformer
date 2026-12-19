"""주장 A~D와 연구 목표의 판정 (기준 문서 3.5·4.7·5.7·6.7·7.1절, Task #19).

    python -m src.eval.final runs/eval/task19/star --causal runs/eval/task19/causal.json

입력 폴더의 judge/results.json, a56.json, b6.json, fingerprint.json, games/results.json을 읽는다. 하나라도 없거나
판정 대상 어댑터가 서로 다르면 오류로 멈춘다. --causal이 없으면 D를 판정하지 않는다 (α = 0 기준선).
결과: {폴더}/final.json, {폴더}/final.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.eval.causal import combine
from src.eval.judge import combine_b
from src.players import PLAYERS

NAMES = tuple(PLAYERS)
LABELS = {"tal": "탈", "karpov": "카르포프", "smyslov": "스미슬로프"}
PASS, PARTIAL, FAIL, HOLD = "통과", "부분 통과", "실패", "판정 보류"
KNOWN = {PASS, FAIL, HOLD}


def claim_a(verdicts: dict[str, dict[str, str]]) -> str:
    """verdicts[기사][A1·A2·A3·A5·A6] (3.5절, 2.5절)."""
    flat = [verdicts[name][key] for name in NAMES for key in ("A1", "A2", "A3", "A5", "A6")]
    if FAIL in flat:
        return FAIL
    if all(v == PASS for v in flat):
        return PASS
    return PARTIAL if PASS in flat else HOLD


def claim_b(b3: str, b10: str, b4: str, b6: str, b8: str) -> dict[str, str]:
    """4.7절과 정정 (2026-12-19): B3 보류가 먼저, 다음이 어느 층이든 실패."""
    free, feature = combine_b(b3, b10), combine([b8, b6, b4])
    if b3 == HOLD:
        total = HOLD
    elif FAIL in (free, feature):
        total = FAIL
    elif free == PASS:
        total = PASS if feature == PASS else PARTIAL
    else:
        total = HOLD
    return {"free": free, "feature": feature, "B": total}


def claim_c(verdicts: dict[str, dict[str, str]]) -> str:
    return combine(verdicts[name][key] for name in NAMES for key in ("C1", "C2", "C3", "C4"))


def conclusion(a: str, b: str, c: str, d: str | None) -> list[str]:
    """7.1절. 실패 쪽 결론이 먼저이고, A와 C가 모두 실패면 둘 다 적는다."""
    failures = [text for verdict, text in ((c, "기력 유지 실패"), (a, "재현 실패")) if verdict == FAIL]
    if failures:
        return failures
    if a != PASS or c != PASS:  # A 부분 통과도 판정 보류다 (7.1절 정정, 2026-12-19)
        return ["판정 보류"]
    if b == PASS:
        return ["목표 달성 (설계 효과 포함)" if d == PASS else "목표 달성"]
    return ["부분 달성: 특성 축 미확인" if b == PARTIAL else "부분 달성: 재현만"]


def read(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"{path}가 없다. 판정하지 않는다")
    return json.loads(path.read_text(encoding="utf-8"))


def collect(folder: Path) -> dict:
    """결과 파일 → 지표별 판정. 어댑터가 서로 다른 파일은 섞지 않는다."""
    judge, a56 = read(folder / "judge" / "results.json"), read(folder / "a56.json")
    b6, finger = read(folder / "b6.json"), read(folder / "fingerprint.json")
    match = read(folder / "games" / "results.json")
    adapters = dict(zip(NAMES, judge["main"]))
    others = {"a56.json": a56["adapters"], "fingerprint.json": finger["adapters"],
              "b6.json": {n: b6["adapters"][n]["model"] for n in NAMES}}
    for name, found in others.items():
        if found != adapters:
            raise SystemExit(f"{name}의 어댑터 {found}가 judge의 {adapters}와 다르다")
    missing = [m for m in adapters.values() if any(m not in match[k] for k in ("C1", "C2", "C4"))]
    if missing:
        raise SystemExit(f"games/results.json에 {missing}의 C1·C2·C4가 없다")
    a = {n: {**{k: judge["A"][n]["verdict"][k] for k in ("A1", "A2", "A3")},
             "A5": a56["players"][n]["all"]["a5"]["verdict"], "A6": a56["players"][n]["all"]["a6"]["verdict"]}
         for n in NAMES}
    c = {n: {**{k: match[k][m]["verdict"] for k in ("C1", "C2", "C4")}, "C3": judge["C3"][n]["verdict"]}
         for n, m in adapters.items()}
    b = {"B3": judge["B2_B3"]["B3"], "B10": judge["B10"]["B10"], "B4": finger["B4"]["B4"], "B6": b6["B6"],
         "B8": finger["B8"]["B8"]}
    for verdict in [v for row in (*a.values(), *c.values(), b) for v in row.values()]:
        if verdict not in KNOWN:
            raise SystemExit(f"알 수 없는 판정: {verdict!r}")
    return {"adapters": adapters, "A": a, "B": b, "C": c}


def final(folder: Path, causal: Path | None = None) -> dict:
    parts = collect(Path(folder))
    a, c = claim_a(parts["A"]), claim_c(parts["C"])
    b = claim_b(**{k.lower(): parts["B"][k] for k in ("B3", "B10", "B4", "B6", "B8")})
    d = read(Path(causal)) if causal else None
    held = [f"{LABELS[n]} {k}" for part in ("A", "C") for n in NAMES for k, v in parts[part][n].items() if v == HOLD]
    held += [k for k, v in parts["B"].items() if v == HOLD] + ([k for k, v in d["verdict"].items() if v == HOLD] if d else [])
    return {**parts, "verdict": {"A": a, "B": b["B"], "B_layers": {"특성 없는 층": b["free"], "특성 있는 층": b["feature"]},
                                 "C": c, "D": d["D"] if d else None},
            "D": d["verdict"] if d else None, "held": held, "conclusion": conclusion(a, b["B"], c, d["D"] if d else None)}


def report(result: dict) -> str:
    v = result["verdict"]
    head = " | ".join(f"{LABELS[n]} ({result['adapters'][n]})" for n in NAMES)
    lines = [f"# 종합 판정: {', '.join(result['conclusion'])}", "", "| 주장 | 판정 |", "|---|---|",
             f"| A 재현 | {v['A']} |",
             f"| B 분리 | {v['B']} (" + ", ".join(f"{k} {x}" for k, x in v["B_layers"].items()) + ") |",
             f"| C 기력 | {v['C']} |", f"| D 인과 | {v['D'] or '해당 없음'}{' (λ 비교는 탈 한 기사)' if v['D'] else ''} |",
             "", f"| 지표 | {head} |", "|---|---|---|---|"]
    for part, keys in (("A", ("A1", "A2", "A3", "A5", "A6")), ("C", ("C1", "C2", "C3", "C4"))):
        lines += [f"| {k} | " + " | ".join(result[part][n][k] for n in NAMES) + " |" for k in keys]
    lines += ["", "| 세 기사 함께 보는 지표 | 판정 |", "|---|---|"]
    lines += [f"| {k} | {x} |" for k, x in {**result["B"], **(result["D"] or {})}.items()]
    lines += ["", "판정 보류: " + (", ".join(result["held"]) or "없음"), ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--causal", type=Path, default=None)
    args = parser.parse_args(argv)
    result = final(args.folder, args.causal)
    (args.folder / "final.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
                                            newline="\n")
    (args.folder / "final.md").write_text(report(result), encoding="utf-8", newline="\n")
    print(report(result))


if __name__ == "__main__":
    main()
