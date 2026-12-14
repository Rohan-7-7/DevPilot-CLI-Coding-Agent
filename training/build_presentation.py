import csv
import json
import re
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


OUT_DIR = Path(__file__).resolve().parent
PPTX_PATH = OUT_DIR / "DevPilot_Model_Evaluation.pptx"
CHART_PATH = OUT_DIR / "evaluation_graphs.png"
PREDICTIONS_PATH = OUT_DIR / "ollama-evaluation-predictions.json"
METRICS_PATH = OUT_DIR / "ollama-evaluation-metrics.json"
DETAILS_CSV_PATH = OUT_DIR / "ollama-evaluation-metrics.csv"

BASE_MODEL = "qwen2.5-coder:3b"
TUNED_MODEL = "devpilot-qwen-ft:latest"
MODEL_NAMES = [BASE_MODEL, TUNED_MODEL]
MODEL_LABELS = ["Base Qwen", "Fine-tuned Qwen"]

CORRECT = [0, 0]
PARTIAL = [1, 1]
WRONG = [7, 7]
METRICS = {}

QUESTIONS = [
    ("Staged file changes", "Wrong", "Wrong"),
    ("Approval choices", "Partial", "Wrong"),
    ("Shell working directory", "Wrong", "Wrong"),
    ("Default Ollama API URL", "Wrong", "Partial"),
    ("After Ask Mode answer", "Wrong", "Wrong"),
    ("Default model provider", "Wrong", "Wrong"),
    ("node_modules search", "Wrong", "Wrong"),
    ("Shell approval safety*", "Wrong", "Wrong"),
]

NAVY = "#101827"
PANEL = "#1B2638"
WHITE = "#F5F7FA"
MUTED = "#AAB6C6"
CYAN = "#42C5D8"
GREEN = "#42B883"
AMBER = "#F2B84B"
RED = "#EC6A73"
GRID = "#344158"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def measure_predictions() -> None:
    payload = json.loads(PREDICTIONS_PATH.read_text(encoding="utf-8"))
    predictions = payload["results"]
    metrics = {}
    detailed_rows = []

    for model_name in MODEL_NAMES:
        model_rows = [row for row in predictions if row["model"] == model_name]
        if len(model_rows) != 8:
            raise ValueError(
                f"Expected 8 predictions for {model_name}, found {len(model_rows)}"
            )
        exact_matches = []
        precisions = []
        recalls = []
        f1_scores = []

        for row in model_rows:
            prediction_tokens = tokenize(row["answer"])
            reference_tokens = tokenize(row["reference"])
            exact_match = prediction_tokens == reference_tokens
            prediction_counts = Counter(prediction_tokens)
            reference_counts = Counter(reference_tokens)
            overlap = sum((prediction_counts & reference_counts).values())
            precision = overlap / len(prediction_tokens) if prediction_tokens else 0.0
            recall = overlap / len(reference_tokens) if reference_tokens else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
            exact_matches.append(exact_match)
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
            detailed_rows.append(
                {
                    "model": model_name,
                    "question": row["question"],
                    "normalized_exact_match": int(exact_match),
                    "token_precision": precision,
                    "token_recall": recall,
                    "token_f1": f1,
                }
            )

        count = len(model_rows)
        metrics[model_name] = {
            "example_count": count,
            "exact_match_accuracy": sum(exact_matches) / count,
            "macro_token_precision": sum(precisions) / count,
            "macro_token_recall": sum(recalls) / count,
            "macro_token_f1": sum(f1_scores) / count,
            "metric_note": (
                "Token overlap uses lowercase regex word tokens and multiset "
                "overlap; P/R/F1 are macro-averaged per answer."
            ),
        }

    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    with DETAILS_CSV_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=detailed_rows[0].keys())
        writer.writeheader()
        writer.writerows(detailed_rows)
    METRICS.clear()
    METRICS.update(metrics)


def color(hex_value: str) -> RGBColor:
    value = hex_value.lstrip("#")
    return RGBColor(*(int(value[i : i + 2], 16) for i in (0, 2, 4)))


def make_graph() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": WHITE,
            "axes.labelcolor": MUTED,
            "xtick.color": WHITE,
            "ytick.color": MUTED,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), facecolor=NAVY)
    for ax in axes:
        ax.set_facecolor(PANEL)
        for spine in ax.spines.values():
            spine.set_color(GRID)

    ax = axes[0]
    x = np.arange(2)
    width = 0.48
    correct_pct = np.array(CORRECT) / 8 * 100
    partial_pct = np.array(PARTIAL) / 8 * 100
    wrong_pct = np.array(WRONG) / 8 * 100
    ax.bar(x, correct_pct, width, color=GREEN, label="Correct")
    ax.bar(x, partial_pct, width, bottom=correct_pct, color=AMBER, label="Partial")
    ax.bar(
        x,
        wrong_pct,
        width,
        bottom=correct_pct + partial_pct,
        color=RED,
        label="Wrong",
    )
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], labels=["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(x, ["Base Qwen", "Fine-tuned Qwen"])
    ax.set_title("Answer ratings (8 questions)", color=WHITE, fontsize=15, pad=15)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)
    for index, (correct, partial, wrong) in enumerate(
        zip(CORRECT, PARTIAL, WRONG, strict=True)
    ):
        ax.text(
            index,
            4,
            f"{correct} correct",
            ha="center",
            va="bottom",
            color=WHITE,
            fontsize=10,
            fontweight="bold",
        )
        ax.text(
            index,
            correct_pct[index] + partial_pct[index] + wrong_pct[index] / 2,
            f"{wrong}/8 wrong",
            ha="center",
            va="center",
            color=WHITE,
            fontsize=12,
            fontweight="bold",
        )
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        labelcolor=WHITE,
        bbox_to_anchor=(0.5, -0.13),
    )

    ax = axes[1]
    positions = np.arange(4)
    bar_width = 0.34
    metric_keys = [
        "exact_match_accuracy",
        "macro_token_precision",
        "macro_token_recall",
        "macro_token_f1",
    ]
    metric_labels = ["Exact match", "Token P", "Token R", "Token F1"]
    metric_colors = [CYAN, GREEN, AMBER, "#B69CFF"]
    base_values = [METRICS[BASE_MODEL][key] * 100 for key in metric_keys]
    tuned_values = [METRICS[TUNED_MODEL][key] * 100 for key in metric_keys]
    base_bars = ax.bar(
        positions - bar_width / 2,
        base_values,
        bar_width,
        color=metric_colors,
        alpha=0.92,
        label="Base Qwen",
    )
    tuned_bars = ax.bar(
        positions + bar_width / 2,
        tuned_values,
        bar_width,
        color=metric_colors,
        alpha=0.45,
        edgecolor=metric_colors,
        linewidth=1.6,
        label="Fine-tuned Qwen",
    )
    ax.set_ylim(0, 45)
    ax.set_yticks([0, 10, 20, 30, 40], labels=["0%", "10%", "20%", "30%", "40%"])
    ax.set_xticks(positions, metric_labels)
    ax.set_title("Text-overlap metrics (macro avg.)", color=WHITE, fontsize=14, pad=15)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.75)
    ax.set_axisbelow(True)
    for bars, values in ((base_bars, base_values), (tuned_bars, tuned_values)):
        for bar, value in zip(bars, values, strict=True):
            ax.annotate(
                f"{value:.1f}%",
                (bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 0)),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                color=WHITE,
                fontsize=8,
                fontweight="bold",
            )
    ax.legend(
        frameon=False,
        labelcolor=WHITE,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, -0.15),
    )

    fig.suptitle(
        "DevPilot model evaluation — answer ratings + token overlap",
        color=WHITE,
        fontsize=21,
        fontweight="bold",
        y=0.99,
    )
    fig.text(
        0.5,
        0.015,
        "Token P/R/F1 use lowercase word-token multiset overlap; P/R/F1 are macro-averaged per answer.",
        color=MUTED,
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.02, 0.09, 0.98, 0.93), w_pad=2.5)
    fig.savefig(CHART_PATH, dpi=180, facecolor=NAVY, bbox_inches="tight")
    plt.close(fig)


def add_background(slide) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color(NAVY)


def add_text(
    slide,
    text: str,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    size: int = 18,
    hex_color: str = WHITE,
    bold: bool = False,
    align=PP_ALIGN.LEFT,
    font: str = "Aptos",
):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.06)
    frame.margin_right = Inches(0.06)
    frame.margin_top = Inches(0.03)
    frame.margin_bottom = Inches(0.02)
    paragraph = frame.paragraphs[0]
    paragraph.alignment = align
    paragraph.space_after = Pt(0)
    run = paragraph.add_run()
    run.text = text
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color(hex_color)
    return box


def add_title(slide, title: str, subtitle: str | None = None) -> None:
    add_text(slide, title, 0.65, 0.4, 12.0, 0.55, size=27, bold=True)
    if subtitle:
        add_text(slide, subtitle, 0.68, 1.02, 12.0, 0.4, size=12, hex_color=MUTED)


def add_footer(slide, number: int) -> None:
    add_text(
        slide,
        f"DevPilot • Ollama evaluation rerun #2 • 19 Oct 2026                                      {number}",
        0.65,
        7.14,
        12.0,
        0.2,
        size=9,
        hex_color=MUTED,
    )


def add_card(slide, x, y, w, h, label, value, caption, accent):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = color(PANEL)
    shape.line.fill.background()
    add_text(slide, label.upper(), x + 0.18, y + 0.18, w - 0.36, 0.28, size=10, hex_color=MUTED, bold=True)
    add_text(slide, value, x + 0.18, y + 0.55, w - 0.36, 0.62, size=34, hex_color=accent, bold=True)
    add_text(slide, caption, x + 0.18, y + 1.18, w - 0.36, h - 1.28, size=11, hex_color=WHITE)


def add_presentation() -> None:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: headline
    slide = prs.slides.add_slide(blank)
    add_background(slide)
    add_text(slide, "DEVPILOT", 0.7, 0.62, 5.3, 0.35, size=12, hex_color=CYAN, bold=True)
    add_text(
        slide,
        "Does fine-tuning help a small model\nanswer questions about its project?",
        0.7,
        1.18,
        11.9,
        1.55,
        size=31,
        bold=True,
    )
    add_text(
        slide,
        "A held-out, no-context comparison of base Qwen and the DevPilot QLoRA adapter",
        0.74,
        2.94,
        11.7,
        0.48,
        size=16,
        hex_color=MUTED,
    )

    add_card(
        slide,
        0.75,
        4.0,
        3.75,
        1.95,
        "Held-out questions",
        "8",
        "Same questions asked of both Ollama models",
        CYAN,
    )
    add_card(
        slide,
        4.8,
        4.0,
        3.75,
        1.95,
        "Strict accuracy",
        "0%",
        "0 fully correct answers for either model",
        RED,
    )
    add_card(
        slide,
        8.85,
        4.0,
        3.75,
        1.95,
        "Macro token F1",
        f"{METRICS[BASE_MODEL]['macro_token_f1'] * 100:.1f}% → {METRICS[TUNED_MODEL]['macro_token_f1'] * 100:.1f}%",
        "Lexical overlap with reference decreased after fine-tuning",
        AMBER,
    )
    add_text(
        slide,
        "Models: qwen2.5-coder:3b  |  devpilot-qwen-ft:latest",
        0.78,
        6.48,
        10.5,
        0.28,
        size=11,
        hex_color=MUTED,
    )
    add_footer(slide, 1)

    # Slide 2: graphs
    slide = prs.slides.add_slide(blank)
    add_background(slide)
    add_title(
        slide,
        "Score comparison",
        "Rerun #2 • direct Ollama API • same 8 questions and system prompt • temperature 0 • no source context",
    )
    slide.shapes.add_picture(str(CHART_PATH), Inches(0.55), Inches(1.48), width=Inches(12.25))
    add_footer(slide, 2)

    # Slide 3: numeric metrics and interpretation
    slide = prs.slides.add_slide(blank)
    add_background(slide)
    add_title(
        slide,
        "Numeric metric results",
        "All scores are recomputed from the saved Ollama answers against the same 8 reference answers.",
    )
    metric_rows = [
        (
            "Exact-match accuracy",
            "exact_match_accuracy",
            "Entire normalized answer must match",
        ),
        (
            "Macro token precision",
            "macro_token_precision",
            "Fraction of generated word tokens found in reference",
        ),
        (
            "Macro token recall",
            "macro_token_recall",
            "Fraction of reference word tokens found in generated answer",
        ),
        (
            "Macro token F1",
            "macro_token_f1",
            "Harmonic mean of per-answer token precision and recall",
        ),
    ]
    table_x, table_y = 0.72, 1.72
    col_widths = [3.0, 1.9, 2.15, 4.65]
    row_height = 0.68
    header = ["Metric", "Base Qwen", "Fine-tuned", "Definition"]
    x = table_x
    for label, width in zip(header, col_widths, strict=True):
        shape = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(x),
            Inches(table_y),
            Inches(width),
            Inches(row_height),
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = color("#26354B")
        shape.line.fill.background()
        add_text(
            slide,
            label,
            x + 0.12,
            table_y + 0.17,
            width - 0.24,
            0.32,
            size=11,
            bold=True,
        )
        x += width
    for index, (label, key, definition) in enumerate(metric_rows):
        y = table_y + row_height * (index + 1)
        values = [
            label,
            f"{METRICS[BASE_MODEL][key] * 100:.1f}%",
            f"{METRICS[TUNED_MODEL][key] * 100:.1f}%",
            definition,
        ]
        x = table_x
        for column, (value, width) in enumerate(zip(values, col_widths, strict=True)):
            shape = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE,
                Inches(x),
                Inches(y),
                Inches(width),
                Inches(row_height),
            )
            shape.fill.solid()
            shape.fill.fore_color.rgb = color(PANEL if index % 2 == 0 else "#151F2F")
            shape.line.fill.background()
            add_text(
                slide,
                value,
                x + 0.12,
                y + 0.13,
                width - 0.24,
                0.42,
                size=11 if column != 3 else 10,
                hex_color=CYAN if column in (1, 2) else WHITE,
                bold=column in (1, 2),
            )
            x += width
    add_text(
        slide,
        "Metric interpretation",
        0.78,
        5.45,
        3.0,
        0.35,
        size=17,
        bold=True,
    )
    add_text(
        slide,
        (
            f"Fine-tuning changed macro token F1 by "
            f"{(METRICS[TUNED_MODEL]['macro_token_f1'] - METRICS[BASE_MODEL]['macro_token_f1']) * 100:+.1f} "
            "percentage points. Token overlap is a lexical similarity measure, not semantic correctness. "
            "Exact match is 0% for both models; manual review also found only one partial answer per model."
        ),
        0.82,
        5.91,
        11.7,
        0.7,
        size=13,
        hex_color=MUTED,
    )
    add_footer(slide, 3)

    # Slide 4: question-level rubric
    slide = prs.slides.add_slide(blank)
    add_background(slide)
    add_title(
        slide,
        "Question-by-question ratings",
        "Both models answered without DevPilot source files or retrieval context.",
    )
    x0, y0 = 0.68, 1.68
    widths = [5.25, 3.1, 3.1]
    row_h = 0.48
    headers = ["Question topic", "Base Qwen", "Fine-tuned"]
    x = x0
    for header, width in zip(headers, widths, strict=True):
        shape = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(x), Inches(y0), Inches(width), Inches(row_h)
        )
        shape.fill.solid()
        shape.fill.fore_color.rgb = color("#26354B")
        shape.line.fill.background()
        add_text(slide, header, x + 0.1, y0 + 0.08, width - 0.2, 0.28, size=12, bold=True)
        x += width
    for i, (topic, base_status, tuned_status) in enumerate(QUESTIONS):
        y = y0 + row_h * (i + 1)
        row_fill = PANEL if i % 2 == 0 else "#151F2F"
        x = x0
        cells = [topic, base_status, tuned_status]
        for column, (value, width) in enumerate(zip(cells, widths, strict=True)):
            shape = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(width), Inches(row_h)
            )
            shape.fill.solid()
            shape.fill.fore_color.rgb = color(row_fill)
            shape.line.fill.background()
            status_color = (
                GREEN if value == "Correct" else AMBER if value == "Partial" else RED
            )
            add_text(
                slide,
                value,
                x + 0.1,
                y + 0.09,
                width - 0.2,
                0.27,
                size=11,
                hex_color=status_color if column else WHITE,
                bold=column > 0,
            )
            x += width
    add_text(
        slide,
        "* The shell question wording was ambiguous; intended rubric: queued shell commands execute only after approval. Both models incorrectly claimed pre-approval behavior.",
        0.72,
        6.22,
        11.85,
        0.58,
        size=9,
        hex_color=MUTED,
    )
    add_footer(slide, 4)

    # Slide 5: takeaways and limitations
    slide = prs.slides.add_slide(blank)
    add_background(slide)
    add_title(slide, "What the result tells us", "A useful prototype finding—not a general model benchmark.")
    add_card(
        slide,
        0.72,
        1.65,
        5.8,
        1.65,
        "Observed",
        "7 / 8 wrong",
        "Both models frequently invented project behavior or gave incorrect facts.",
        RED,
    )
    add_card(
        slide,
        6.82,
        1.65,
        5.8,
        1.65,
        "Safety signal",
        "Both failed",
        "Both incorrectly answered the shell-command approval question.",
        AMBER,
    )
    add_text(slide, "Limitations", 0.78, 3.75, 3.0, 0.35, size=18, bold=True)
    limitations = [
        "Only 8 held-out questions; results are exploratory and not statistically generalizable.",
        "Manual correct / partial / wrong grading; not an automated or independently validated benchmark.",
        "The safety question wording is ambiguous and should be clarified in a future test.",
        "This was a no-context test; a separate source-grounded/retrieval test is not included here.",
    ]
    y = 4.2
    for item in limitations:
        add_text(slide, "•", 0.84, y, 0.22, 0.32, size=17, hex_color=CYAN, bold=True)
        add_text(slide, item, 1.12, y, 11.1, 0.43, size=13, hex_color=WHITE)
        y += 0.51
    add_text(
        slide,
        "Next experiment: provide relevant source files at answer time (retrieval), then compare all variants on a larger, clearer held-out set.",
        0.82,
        6.35,
        11.65,
        0.45,
        size=13,
        hex_color=CYAN,
        bold=True,
    )
    add_footer(slide, 5)

    prs.core_properties.title = "DevPilot Model Evaluation"
    prs.core_properties.subject = "Base Qwen vs. fine-tuned Qwen held-out evaluation"
    prs.core_properties.author = "DevPilot project"
    prs.save(PPTX_PATH)


def main() -> None:
    measure_predictions()
    make_graph()
    add_presentation()
    print(f"PowerPoint saved: {PPTX_PATH}")
    print(f"Graph saved: {CHART_PATH}")
    print("Manual outcomes per model: 0 correct, 1 partial, 7 wrong (n=8).")
    print("Metrics: " + json.dumps(METRICS, indent=2))
    print(f"Detailed question-level metrics: {DETAILS_CSV_PATH}")


if __name__ == "__main__":
    main()
