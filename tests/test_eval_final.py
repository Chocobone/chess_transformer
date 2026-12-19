"""종합 판정 규칙: 기준 문서 3.5·4.7·5.7·6.7·7.1절의 표 (Task #19)."""

import json

import pytest

from src.eval import final
from src.eval.final import FAIL, HOLD, NAMES, PARTIAL, PASS

A_KEYS, C_KEYS = ("A1", "A2", "A3", "A5", "A6"), ("C1", "C2", "C3", "C4")


def table(keys, **change):
    out = {n: dict.fromkeys(keys, PASS) for n in NAMES}
    for spot, verdict in change.items():
        name, key = spot.split("_")
        out[name][key] = verdict
    return out


def test_claim_a():
    assert final.claim_a(table(A_KEYS)) == PASS
    assert final.claim_a(table(A_KEYS, tal_A5=HOLD)) == PARTIAL
    assert final.claim_a(table(A_KEYS, tal_A5=HOLD, smyslov_A2=FAIL)) == FAIL
    assert final.claim_a({n: dict.fromkeys(A_KEYS, HOLD) for n in NAMES}) == HOLD


@pytest.mark.parametrize("b3,b10,b4,b6,b8,expected", [
    (PASS, PASS, PASS, PASS, PASS, PASS),
    (PASS, PASS, HOLD, PASS, PASS, PARTIAL),  # 이번 과제에서 가능한 가장 좋은 결과
    (PASS, PASS, HOLD, FAIL, PASS, FAIL),
    (PASS, HOLD, HOLD, PASS, PASS, HOLD),
    (PASS, HOLD, HOLD, FAIL, PASS, FAIL),  # 특성 없는 층 보류 + 특성 있는 층 실패
    (HOLD, PASS, HOLD, FAIL, PASS, HOLD),  # B3 보류가 먼저다
    (HOLD, FAIL, PASS, PASS, PASS, HOLD),
    (FAIL, PASS, PASS, PASS, PASS, FAIL),
    (PASS, FAIL, PASS, PASS, PASS, FAIL),
])
def test_claim_b(b3, b10, b4, b6, b8, expected):
    assert final.claim_b(b3, b10, b4, b6, b8)["B"] == expected


def test_claim_c():
    assert final.claim_c(table(C_KEYS)) == PASS
    assert final.claim_c(table(C_KEYS, karpov_C2=HOLD)) == HOLD
    assert final.claim_c(table(C_KEYS, karpov_C2=HOLD, tal_C4=FAIL)) == FAIL


@pytest.mark.parametrize("a,b,c,d,expected", [
    (PASS, PASS, PASS, PASS, ["목표 달성 (설계 효과 포함)"]),
    (PASS, PASS, PASS, HOLD, ["목표 달성"]),
    (PASS, PASS, PASS, None, ["목표 달성"]),
    (PASS, PARTIAL, PASS, PASS, ["부분 달성: 특성 축 미확인"]),
    (PASS, FAIL, PASS, PASS, ["부분 달성: 재현만"]),
    (PASS, HOLD, PASS, PASS, ["부분 달성: 재현만"]),
    (PASS, PASS, FAIL, PASS, ["기력 유지 실패"]),
    (FAIL, PASS, PASS, PASS, ["재현 실패"]),
    (FAIL, FAIL, FAIL, FAIL, ["기력 유지 실패", "재현 실패"]),
    (HOLD, PASS, PASS, PASS, ["판정 보류"]),
    (PASS, PASS, HOLD, PASS, ["판정 보류"]),
    (PARTIAL, PARTIAL, PASS, PASS, ["판정 보류"]),
    (PARTIAL, PASS, FAIL, PASS, ["기력 유지 실패"]),
])
def test_conclusion(a, b, c, d, expected):
    assert final.conclusion(a, b, c, d) == expected


def write(folder, adapters=("T", "K", "S")):
    def put(name, value):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    mine = dict(zip(NAMES, adapters))
    put("judge/results.json", {"main": list(adapters), "A": {n: {"verdict": {"A1": PASS, "A2": PASS, "A3": PASS}} for n in NAMES},
                               "B2_B3": {"B3": PASS}, "B10": {"B10": PASS}, "C3": {n: {"verdict": PASS} for n in NAMES}})
    put("a56.json", {"adapters": mine, "players": {n: {"all": {"a5": {"verdict": PASS}, "a6": {"verdict": PASS}}} for n in NAMES}})
    put("b6.json", {"adapters": {n: {"model": m} for n, m in mine.items()}, "B6": PASS})
    put("fingerprint.json", {"adapters": mine, "B4": {"B4": HOLD}, "B8": {"B8": PASS}})
    put("games/results.json", {k: {m: {"verdict": PASS} for m in adapters} for k in ("C1", "C2", "C4")})
    put("causal.json", {"D": HOLD, "verdict": {"D1": PASS, "D2": PASS, "D3": HOLD, "D6": PASS, "D8": PASS}})


def test_final_reads_results(tmp_path, capsys):
    write(tmp_path)
    final.main([str(tmp_path), "--causal", str(tmp_path / "causal.json")])
    result = json.loads((tmp_path / "final.json").read_text(encoding="utf-8"))
    assert result["conclusion"] == ["부분 달성: 특성 축 미확인"] and result["held"] == ["B4", "D3"]
    assert "λ 비교는 탈 한 기사" in capsys.readouterr().out
    assert final.final(tmp_path)["verdict"]["D"] is None


def test_final_refuses_missing_or_mixed_inputs(tmp_path):
    write(tmp_path)
    (tmp_path / "b6.json").unlink()
    with pytest.raises(SystemExit, match="b6.json"):
        final.final(tmp_path)
    write(tmp_path)
    mixed = json.loads((tmp_path / "a56.json").read_text(encoding="utf-8"))
    mixed["adapters"]["tal"] = "R1"
    (tmp_path / "a56.json").write_text(json.dumps(mixed))
    with pytest.raises(SystemExit, match="a56.json"):
        final.final(tmp_path)
