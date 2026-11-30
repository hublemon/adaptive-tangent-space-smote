"""python -m analysis.tables_md

Render the report's tables as Markdown from ``results/v0.2/tables``.

The output, ``results/v0.2/TABLES.md``, is generated: every number in
``results/v0.2/REPORT.md`` can be checked against it.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import stats

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "v0.2"
VERDICT_KO = {
    "gain": "이득",
    "harm": "손해",
    "equivalent": "실질적 동등",
    "undetermined": "불확정",
    "no data": "자료 없음",
}


def number(value, digits=4, signed=False):
    if value is None or pd.isna(value):
        return "–"
    return f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"


def interval(low, high, digits=4):
    if pd.isna(low) or pd.isna(high):
        return "–"
    return f"[{low:+.{digits}f}, {high:+.{digits}f}]"


def markdown(headers, rows, align=None):
    align = align or ["---"] * len(headers)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def contrast_rows(table, key_columns):
    rows = []
    for record in table.itertuples():
        rows.append(
            [
                *[getattr(record, key) for key in key_columns],
                int(record.n),
                number(record.mean, signed=True),
                number(record.sd),
                interval(record.ci_low, record.ci_high),
                VERDICT_KO.get(record.verdict, record.verdict),
                number(record.wilcoxon_p, 4),
            ]
        )
    return rows


def synthetic_sections(tables):
    out = []
    primary = pd.read_csv(tables / "primary_family.csv")
    rows = [
        [*row[:2], *row[2:], number(p, 4)]
        for row, p in zip(contrast_rows(primary, ["family", "contrast"]), primary["holm_p"])
    ]
    out.append(
        "## 주 가족: S1·S2 중심점의 P1–P7\n\n"
        "구간은 수준 1−0.05/14의 BCa 부트스트랩 구간이다. "
        "판정은 이 구간과 ROPE ±0.005의 비교다.\n\n"
        + markdown(
            ["계열", "대비", "n", "평균 ΔAP", "SD", "보정 구간", "판정", "Wilcoxon p", "Holm p"],
            rows,
            ["---", "---", "---:", "---:", "---:", "---", "---", "---:", "---:"],
        )
    )
    centres = pd.read_csv(tables / "centre_contrasts.csv")
    out.append(
        "## 계열 중심점의 모든 대비 (95% 구간)\n\n"
        + markdown(
            ["계열", "대비", "n", "평균 ΔAP", "SD", "95% 구간", "판정", "Wilcoxon p"],
            contrast_rows(centres.sort_values(["family", "contrast"]), ["family", "contrast"]),
            ["---", "---", "---:", "---:", "---:", "---", "---", "---:"],
        )
    )
    grid = pd.read_csv(tables / "grid_nmin_r.csv")
    for name in ("P1", "P7"):
        part = grid[grid["contrast"] == name].sort_values(["family", "r", "n_min"])
        rows = []
        for record in part.itertuples():
            fixed = isinstance(record.constructed, str) and record.constructed != ""
            rows.append(
                [
                    record.family,
                    record.r,
                    record.n_min,
                    int(record.n),
                    number(record.mean, signed=True),
                    interval(record.ci_low, record.ci_high),
                    VERDICT_KO.get(record.verdict, record.verdict),
                    "–" if fixed else number(record.q, 4),
                    "구성상" if fixed else ("예측 영역" if record.predicted_gain else ""),
                ]
            )
        out.append(
            f"## 격자 (n_min × r): {name}\n\n"
            + markdown(
                ["계열", "r", "n_min", "n", "평균 ΔAP", "95% 구간", "판정", "FDR q", "비고"],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---", "---", "---:", "---"],
            )
        )
    sweep = pd.read_csv(tables / "sweep_S1.csv")
    if len(sweep) and "n_min" in sweep.columns:
        part = sweep[sweep["contrast"].isin(["P1", "P7"])].sort_values(
            ["contrast", "n_min", "r", "D", "sigma", "IR"]
        )
        rows = [
            [
                r.contrast,
                r.n_min,
                r.r,
                r.D,
                f"{r.sigma:g}",
                r.IR,
                int(r.n),
                number(r.mean, signed=True),
                interval(r.ci_low, r.ci_high),
                VERDICT_KO.get(r.verdict, r.verdict),
            ]
            for r in part.itertuples()
        ]
        out.append(
            "## S1 단일 변수 스위프: P1, P7\n\n"
            + markdown(
                ["대비", "n_min", "r", "D", "σ⊥", "IR", "n", "평균 ΔAP", "95% 구간", "판정"],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---"],
            )
        )
    support_path = tables / "s4_support_rule_intrusion.csv"
    if support_path.exists():
        support = pd.read_csv(support_path).sort_values(["rho_obs", "n_min"])
        rows = [
            [
                f"{r.rho_obs:g}",
                r.n_min,
                int(r.n),
                number(r.G3A1, 3),
                number(r.G3A2, 3),
                number(r.mean, signed=True),
                interval(r.ci_low, r.ci_high),
                "구성상" if r.constructed else number(r.q, 4),
            ]
            for r in support.itertuples()
        ]
        out.append(
            "## S4: 소수 지지 규칙과 침범률 (G3·A2 − G3·A1)\n\n"
            + markdown(
                ["ρ_obs", "n_min", "n", "A1 침범률", "A2 침범률", "차이", "95% 구간", "FDR q"],
                rows,
                ["---:", "---:", "---:", "---:", "---:", "---:", "---", "---:"],
            )
        )
    distance_path = tables / "s2cap_projection_manifold_distance.csv"
    if distance_path.exists():
        distance = pd.read_csv(distance_path).sort_values(["curvature", "sigma"])
        rows = [
            [
                f"{r.curvature:g}",
                f"{r.sigma:g}",
                int(r.n),
                number(r.G2A2, 4),
                number(r.G3A2, 4),
                number(r.mean, signed=True),
                interval(r.ci_low, r.ci_high),
                {"closer": "가까워짐", "farther": "멀어짐", "unclear": "불명확"}[r.sign],
            ]
            for r in distance.itertuples()
        ]
        out.append(
            "## S2cap: 접공간 사영과 참 다양체까지 거리 (G3·A2 − G2·A2)\n\n"
            + markdown(
                ["곡률 1/R", "σ⊥", "n", "G2·A2 거리", "G3·A2 거리", "차이", "95% 구간", "부호"],
                rows,
                ["---:", "---:", "---:", "---:", "---:", "---:", "---", "---"],
            )
        )
    arms = pd.read_csv(tables / "arms_at_centres.csv")
    for family, part in arms.groupby("family"):
        part = part.sort_values("ap", ascending=False)
        rows = [
            [
                r.arm,
                int(r.n),
                number(r.ap),
                number(r.ap_se),
                number(getattr(r, "bayes_regret", float("nan")), 3),
                number(getattr(r, "intrusion_rate", float("nan")), 3),
                number(getattr(r, "manifold_distance_over_sigma", float("nan")), 2),
                number(getattr(r, "spread_nearest", float("nan")), 3),
                number(getattr(r, "path_simplex", float("nan")), 2),
                number(getattr(r, "acceptance_rate", float("nan")), 2),
            ]
            for r in part.itertuples()
        ]
        out.append(
            f"## {family} 중심점: 팔별 AP와 기하 지표\n\n"
            + markdown(
                [
                    "팔",
                    "n",
                    "AP",
                    "SE",
                    "베이즈 후회",
                    "침범률",
                    "다양체 거리/σ",
                    "퍼짐",
                    "simplex 비율",
                    "수용률",
                ],
                rows,
                ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
            )
        )
    secondary_path = tables / "centre_secondary_metrics.csv"
    if secondary_path.exists():
        secondary = pd.read_csv(secondary_path)
        names = {"P1": "P1 (G3·A2 − G0·A2)", "A2_vs_A0": "G3·A2 − SMOTE", "vs_none": "G3·A2 − none"}
        part = secondary[secondary["family"].isin(["S1", "S2"])].sort_values(
            ["family", "contrast", "metric"]
        )
        rows = [
            [
                r.family,
                names[r.contrast],
                r.metric,
                int(r.n),
                number(r.mean, signed=True),
                interval(r.ci_low, r.ci_high),
            ]
            for r in part.itertuples()
        ]
        out.append(
            "## 보조 지표: S1·S2 중심점의 짝 차이 (95% 구간, 기술 통계)\n\n"
            "Brier와 ECE는 작을수록 좋다. 나머지는 클수록 좋다.\n\n"
            + markdown(
                ["계열", "대비", "지표", "n", "평균 차이", "95% 구간"],
                rows,
                ["---", "---", "---", "---:", "---:", "---"],
            )
        )
    by_classifier_path = tables / "centre_contrasts_by_classifier.csv"
    if by_classifier_path.exists():
        each = pd.read_csv(by_classifier_path)
        part = each[each["family"].isin(["S1", "S2"])].sort_values(
            ["family", "contrast", "classifier"]
        )
        out.append(
            "## 분류기별: S1·S2 중심점의 P1, P7 (95% 구간)\n\n"
            + markdown(
                ["계열", "대비", "분류기", "n", "평균 ΔAP", "SD", "95% 구간", "판정", "Wilcoxon p"],
                contrast_rows(part, ["family", "contrast", "classifier"]),
                ["---", "---", "---", "---:", "---:", "---:", "---", "---", "---:"],
            )
        )
    failures = pd.read_csv(tables / "failures_synthetic.csv")
    if len(failures):
        rows = [[r.cell, r.arm, r.classifier, r.error, r.rows] for r in failures.itertuples()]
        out.append(
            "## 합성 실험의 실패 (대치하지 않음)\n\n"
            + markdown(["셀", "팔", "분류기", "오류", "행 수"], rows)
        )
    else:
        out.append("## 합성 실험의 실패\n\n실패한 행은 없다.")
    return out


def real_sections(tables):
    out = []
    cross = pd.read_csv(tables / "real_cross_dataset.csv")
    rows = []
    for r in cross.itertuples():
        rows.append(
            [
                r.contrast,
                int(r.n),
                number(r.mean, signed=True),
                interval(r.ci_low, r.ci_high),
                VERDICT_KO.get(r.verdict, r.verdict),
                number(r.wilcoxon_p, 4),
                number(getattr(r, "p_reference", float("nan")), 3),
                number(getattr(r, "p_rope", float("nan")), 3),
                number(getattr(r, "p_arm", float("nan")), 3),
            ]
        )
    out.append(
        "## 실데이터: 데이터셋 간 검정 (데이터셋별 평균 ΔAP_norm)\n\n"
        + markdown(
            [
                "대비",
                "데이터셋 수",
                "평균",
                "95% 구간",
                "판정",
                "Wilcoxon p",
                "P(기준 우세)",
                "P(ROPE)",
                "P(팔 우세)",
            ],
            rows,
            ["---", "---:", "---:", "---", "---", "---:", "---:", "---:", "---:"],
        )
    )
    table = pd.read_csv(tables / "real_by_dataset.csv").sort_values("P1", ascending=False)
    within = pd.read_csv(tables / "real_within_dataset.csv")
    within = within[within["contrast"] == "P1"].set_index("dataset")
    rows = []
    for r in table.itertuples():
        w = within.loc[r.dataset]
        rows.append(
            [
                r.dataset,
                number(r.P1, signed=True),
                interval(w.ci_low, w.ci_high) if not r.few_test_positives else "(양성 부족)",
                number(r.P7, signed=True),
                {"gain": "이득 기대", "no gain": "기대 안 함"}.get(r.expected, "–"),
                "이득" if r.observed_gain else "없음",
                "○" if r.hit else "×",
                "이산" if r.mostly_discrete else "",
            ]
        )
    out.append(
        "## 실데이터: 데이터셋별 P1과 사전 분류\n\n"
        + markdown(
            ["데이터셋", "P1 ΔAP_norm", "보정 95% 구간", "P7", "사전 분류", "관측", "적중", "비고"],
            rows,
            ["---", "---:", "---", "---:", "---", "---", "---", "---"],
        )
    )
    ranks = pd.read_csv(tables / "real_method_ranks.csv")
    friedman = json.loads((tables / "real_friedman.json").read_text())
    rows = [[r.arm, number(r.average_rank, 2), number(r.mean_ap_norm)] for r in ranks.itertuples()]
    out.append(
        "## 실데이터: 방법별 평균 순위\n\n"
        f"데이터셋 {friedman['n']}개, 방법 {friedman['k']}개. Friedman p = {friedman['p']:.3g}, "
        f"Nemenyi 임계차 = {friedman['critical_difference']:.2f}.\n\n"
        + markdown(["팔", "평균 순위", "평균 AP_norm"], rows, ["---", "---:", "---:"])
    )
    eligibility = pd.read_csv(tables / "real_eligibility.csv").fillna("")
    excluded = eligibility[eligibility["exclusion"] != ""]
    rows = [[r.dataset, r.exclusion] for r in excluded.itertuples()]
    out.append(
        "## 실데이터: 검정에서 뺀 데이터셋\n\n"
        + (markdown(["데이터셋", "이유"], rows) if rows else "뺀 데이터셋은 없다.")
    )
    return out


def cost_sections(tables):
    summary = pd.read_csv(tables / "cost_summary.csv")
    by_n = summary[summary["axis"] == "n"]
    out = []
    for data, part in by_n.groupby("data"):
        wide = part.pivot_table(index="method", columns="n", values="seconds", aggfunc="first")
        status = part.pivot_table(index="method", columns="n", values="status", aggfunc="first")
        rows = []
        for method in wide.index:
            cells = []
            for n in wide.columns:
                state = status.loc[method, n] if n in status.columns else None
                value = wide.loc[method, n]
                cells.append(
                    number(value, 3)
                    if state == "ok"
                    else {"timeout": "초과", "skipped": "생략"}.get(state, "–")
                )
            rows.append([method, *cells])
        out.append(
            f"## 비용: 행 수에 따른 fit_resample 시간(초, 중앙값) — {data}, d=16\n\n"
            + markdown(
                ["방법", *[f"n={n:,}" for n in wide.columns]],
                rows,
                ["---"] + ["---:"] * len(wide.columns),
            )
        )
    slopes = pd.read_csv(tables / "cost_slopes.csv")
    rows = [[r.method, r.data, number(r.slope, 2), r.sizes] for r in slopes.itertuples()]
    out.append(
        "## 비용: log–log 기울기\n\n"
        + markdown(["방법", "데이터", "기울기", "적합에 쓴 n"], rows, ["---", "---", "---:", "---"])
    )
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args(argv)
    tables = args.base / "tables"
    sections = [
        "# ATS-SMOTE v0.2 결과 표 (자동 생성)",
        (
            "`python -m analysis.report all && python -m analysis.tables_md`로 "
            f"원자료에서 다시 만든다. ROPE = ΔAP ±{stats.ROPE}."
        ),
    ]
    if (tables / "primary_family.csv").exists():
        sections += synthetic_sections(tables)
    if (tables / "real_cross_dataset.csv").exists():
        sections += real_sections(tables)
    if (tables / "cost_summary.csv").exists():
        sections += cost_sections(tables)
    (args.base / "TABLES.md").write_text("\n\n".join(sections) + "\n")
    print(f"wrote {args.base / 'TABLES.md'} with {len(sections) - 2} sections")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
