#!/usr/bin/env python3
"""
Generate thesis figures from Voice-RAG experiment results.
Creates publication-quality visualizations for Chapter 6 (Results).
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
# Set style for thesis-quality figures
plt.style.use('ggplot')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (8, 5),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

# Color palette
COLORS = {
    'tiny': '#4CAF50',      # Green
    'base': '#2196F3',      # Blue
    'medium': '#FF9800',    # Orange
}

def load_results(results_dir: Path):
    """Load experiment results."""
    # Find latest summary file (try both naming patterns)
    summary_files = list(results_dir.glob('*experiment_summary_*.json'))
    if not summary_files:
        raise FileNotFoundError("No summary files found")

    latest = max(summary_files, key=lambda p: p.stem)
    with open(latest) as f:
        summary = json.load(f)

    # Load detailed results (try both naming patterns)
    csv_files = list(results_dir.glob('*experiment_results_*.csv'))
    latest_csv = max(csv_files, key=lambda p: p.stem)
    detailed = pd.read_csv(latest_csv)

    return summary, detailed


def fig1_asr_accuracy(summary: dict, output_dir: Path):
    """Figure 1: ASR Accuracy (WER and CER) by Whisper Model."""
    fig, ax = plt.subplots(figsize=(8, 5))

    models = [r['whisper_model'] for r in summary['results']]
    wer = [r['avg_wer'] * 100 for r in summary['results']]  # Convert to percentage
    cer = [r['avg_cer'] * 100 for r in summary['results']]

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax.bar(x - width/2, wer, width, label='WER (%)', color='#E57373', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, cer, width, label='CER (%)', color='#81C784', edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Whisper Model')
    ax.set_ylabel('Error Rate (%)')
    ax.set_title('ASR Accuracy: Word Error Rate and Character Error Rate')
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in models])
    ax.legend()
    ax.set_ylim(0, max(max(wer), max(cer)) * 1.3)

    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.2f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig1_asr_accuracy.png')
    plt.savefig(output_dir / 'fig1_asr_accuracy.pdf')
    plt.close()
    print(f"✓ Saved: fig1_asr_accuracy.png/pdf")


def fig2_hit_rate(summary: dict, output_dir: Path):
    """Figure 2: Retrieval Hit Rate at different K values."""
    fig, ax = plt.subplots(figsize=(8, 5))

    models = [r['whisper_model'] for r in summary['results']]
    hr1 = [r['hr_at_1'] * 100 for r in summary['results']]
    hr3 = [r['hr_at_3'] * 100 for r in summary['results']]
    hr5 = [r['hr_at_5'] * 100 for r in summary['results']]

    x = np.arange(len(models))
    width = 0.25

    bars1 = ax.bar(x - width, hr1, width, label='HR@1', color='#5C6BC0', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x, hr3, width, label='HR@3', color='#42A5F5', edgecolor='black', linewidth=0.5)
    bars3 = ax.bar(x + width, hr5, width, label='HR@5', color='#26C6DA', edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Whisper Model')
    ax.set_ylabel('Hit Rate (%)')
    ax.set_title('Retrieval Hit Rate (Page-Based Evaluation)')
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in models])
    ax.legend()
    ax.set_ylim(0, 100)

    # Add value labels
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.0f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_hit_rate.png')
    plt.savefig(output_dir / 'fig2_hit_rate.pdf')
    plt.close()
    print(f"✓ Saved: fig2_hit_rate.png/pdf")


def fig3_latency(summary: dict, output_dir: Path):
    """Figure 3: Latency breakdown by component."""
    fig, ax = plt.subplots(figsize=(8, 5))

    models = [r['whisper_model'] for r in summary['results']]
    asr_lat = [r['avg_asr_latency_ms'] for r in summary['results']]
    retr_lat = [r['avg_retrieval_latency_ms'] for r in summary['results']]

    x = np.arange(len(models))
    width = 0.5

    bars1 = ax.bar(x, asr_lat, width, label='ASR Latency', color='#FF7043', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x, retr_lat, width, bottom=asr_lat, label='Retrieval Latency', color='#66BB6A', edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Whisper Model')
    ax.set_ylabel('Latency (ms)')
    ax.set_title('End-to-End Latency Breakdown')
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in models])
    ax.legend()

    # Add total latency labels
    for i, (a, r) in enumerate(zip(asr_lat, retr_lat)):
        total = a + r
        ax.annotate(f'{total:.0f}ms',
                    xy=(i, total),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_latency.png')
    plt.savefig(output_dir / 'fig3_latency.pdf')
    plt.close()
    print(f"✓ Saved: fig3_latency.png/pdf")


def fig4_error_cascade_analysis(detailed: pd.DataFrame, output_dir: Path):
    """Figure 4: Error Cascade Analysis - WER vs Hit Rate correlation."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Scatter plot of WER vs Hit@5
    ax1 = axes[0]
    for model in detailed['whisper_model'].unique():
        model_data = detailed[detailed['whisper_model'] == model]
        ax1.scatter(model_data['wer'] * 100, model_data['hit_at_5'].astype(int),
                   alpha=0.6, label=model.capitalize(), color=COLORS[model], s=50)

    ax1.set_xlabel('Word Error Rate (%)')
    ax1.set_ylabel('Hit@5 (0 or 1)')
    ax1.set_title('Error Cascade: ASR Errors vs Retrieval Success')
    ax1.legend()
    ax1.set_xlim(-1, max(detailed['wer'] * 100) + 5)

    # Right: Hit rate distribution by WER buckets
    ax2 = axes[1]
    detailed['wer_bucket'] = pd.cut(detailed['wer'] * 100, bins=[0, 1, 5, 10, 50],
                                    labels=['0-1%', '1-5%', '5-10%', '>10%'],
                                    include_lowest=True)

    bucket_stats = detailed.groupby('wer_bucket')['hit_at_5'].mean() * 100
    bucket_counts = detailed.groupby('wer_bucket')['hit_at_5'].count()

    colors = ['#4CAF50', '#8BC34A', '#FFC107', '#F44336']
    bars = ax2.bar(bucket_stats.index, bucket_stats.values, color=colors, edgecolor='black', linewidth=0.5)

    ax2.set_xlabel('WER Bucket')
    ax2.set_ylabel('Hit Rate @ 5 (%)')
    ax2.set_title('Hit Rate by ASR Error Severity')
    ax2.set_ylim(0, 100)

    # Add count labels
    for bar, count in zip(bars, bucket_counts.values):
        height = bar.get_height()
        ax2.annotate(f'n={count}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig4_error_cascade.png')
    plt.savefig(output_dir / 'fig4_error_cascade.pdf')
    plt.close()
    print(f"✓ Saved: fig4_error_cascade.png/pdf")


def fig5_question_difficulty(detailed: pd.DataFrame, output_dir: Path):
    """Figure 5: Question difficulty analysis - which questions consistently fail."""
    fig, ax = plt.subplots(figsize=(12, 6))

    # Calculate hit rate per question across all models
    question_hr = detailed.groupby('question_id').agg({
        'hit_at_5': 'mean',
        'expected_page': 'first'
    }).reset_index()
    question_hr['hit_at_5'] = question_hr['hit_at_5'] * 100

    # Sort by hit rate
    question_hr = question_hr.sort_values('hit_at_5')

    # Color by success rate
    colors = ['#F44336' if hr == 0 else '#FFC107' if hr < 100 else '#4CAF50'
              for hr in question_hr['hit_at_5']]

    bars = ax.barh(range(len(question_hr)), question_hr['hit_at_5'], color=colors,
                   edgecolor='black', linewidth=0.3)

    ax.set_yticks(range(len(question_hr)))
    ax.set_yticklabels([f"Q{qid}" for qid in question_hr['question_id']], fontsize=7)
    ax.set_xlabel('Hit Rate @ 5 (%)')
    ax.set_ylabel('Question ID')
    ax.set_title('Retrieval Success Rate per Question (Averaged Across All Whisper Models)')
    ax.set_xlim(0, 105)

    # Add legend
    legend_elements = [
        mpatches.Patch(color='#F44336', label='Always Failed (0%)'),
        mpatches.Patch(color='#FFC107', label='Partial Success'),
        mpatches.Patch(color='#4CAF50', label='Always Succeeded (100%)')
    ]
    ax.legend(handles=legend_elements, loc='lower right')

    # Add statistics
    always_fail = (question_hr['hit_at_5'] == 0).sum()
    always_pass = (question_hr['hit_at_5'] == 100).sum()
    partial = len(question_hr) - always_fail - always_pass

    stats_text = f"Always Failed: {always_fail}\nPartial: {partial}\nAlways Succeeded: {always_pass}"
    ax.text(0.98, 0.02, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment='bottom', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    plt.tight_layout()
    plt.savefig(output_dir / 'fig5_question_difficulty.png')
    plt.savefig(output_dir / 'fig5_question_difficulty.pdf')
    plt.close()
    print(f"✓ Saved: fig5_question_difficulty.png/pdf")


def fig6_model_comparison_radar(summary: dict, output_dir: Path):
    """Figure 6: Radar chart comparing models across metrics."""
    categories = ['Accuracy\n(1-WER)', 'HR@1', 'HR@3', 'HR@5', 'Speed\n(normalized)']

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]  # Complete the polygon

    # Normalize speed: tiny=fastest=1, medium=slowest=~0.37
    max_latency = max(r['avg_asr_latency_ms'] for r in summary['results'])
    min_latency = min(r['avg_asr_latency_ms'] for r in summary['results'])

    for result in summary['results']:
        model = result['whisper_model']
        # Normalize speed inversely (faster = better = higher)
        speed_norm = 1 - (result['avg_asr_latency_ms'] - min_latency) / (max_latency - min_latency + 1)

        values = [
            (1 - result['avg_wer']),  # Accuracy
            result['hr_at_1'],
            result['hr_at_3'],
            result['hr_at_5'],
            speed_norm
        ]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=model.capitalize(), color=COLORS[model])
        ax.fill(angles, values, alpha=0.25, color=COLORS[model])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    ax.set_title('Multi-Metric Model Comparison', y=1.08)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig6_radar_comparison.png')
    plt.savefig(output_dir / 'fig6_radar_comparison.pdf')
    plt.close()
    print(f"✓ Saved: fig6_radar_comparison.png/pdf")


def fig7_retrieval_score_distribution(detailed: pd.DataFrame, output_dir: Path):
    """Figure 7: Distribution of retrieval scores for hits vs misses."""
    fig, ax = plt.subplots(figsize=(8, 5))

    hits = detailed[detailed['hit_at_5'] == True]['top_score']
    misses = detailed[detailed['hit_at_5'] == False]['top_score']

    ax.hist(hits, bins=20, alpha=0.7, label=f'Hits (n={len(hits)})', color='#4CAF50', edgecolor='black')
    ax.hist(misses, bins=20, alpha=0.7, label=f'Misses (n={len(misses)})', color='#F44336', edgecolor='black')

    ax.axvline(hits.mean(), color='#2E7D32', linestyle='--', linewidth=2, label=f'Hit mean: {hits.mean():.3f}')
    ax.axvline(misses.mean(), color='#C62828', linestyle='--', linewidth=2, label=f'Miss mean: {misses.mean():.3f}')

    ax.set_xlabel('Top-1 Retrieval Score')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Retrieval Scores: Hits vs Misses')
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / 'fig7_score_distribution.png')
    plt.savefig(output_dir / 'fig7_score_distribution.pdf')
    plt.close()
    print(f"✓ Saved: fig7_score_distribution.png/pdf")


def generate_summary_table(summary: dict, output_dir: Path):
    """Generate a LaTeX table for thesis."""
    latex = r"""
\begin{table}[h]
\centering
\caption{Voice-RAG Experiment Results Summary}
\label{tab:results}
\begin{tabular}{lcccccccc}
\toprule
\textbf{Model} & \textbf{WER} & \textbf{CER} & \textbf{HR@1} & \textbf{HR@3} & \textbf{HR@5} & \textbf{ASR (ms)} & \textbf{Retr (ms)} & \textbf{Total (ms)} \\
\midrule
"""

    for r in summary['results']:
        latex += f"{r['whisper_model'].capitalize()} & {r['avg_wer']*100:.2f}\\% & {r['avg_cer']*100:.2f}\\% & "
        latex += f"{r['hr_at_1']*100:.0f}\\% & {r['hr_at_3']*100:.0f}\\% & {r['hr_at_5']*100:.0f}\\% & "
        latex += f"{r['avg_asr_latency_ms']:.0f} & {r['avg_retrieval_latency_ms']:.0f} & {r['total_latency_ms']:.0f} \\\\\n"

    latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""

    with open(output_dir / 'results_table.tex', 'w') as f:
        f.write(latex)
    print(f"✓ Saved: results_table.tex")


def analyze_failed_questions(detailed: pd.DataFrame, qa_file: Path, output_dir: Path):
    """Analyze which questions consistently fail and why."""
    with open(qa_file) as f:
        qa_data = json.load(f)

    qa_dict = {q['id']: q for q in qa_data}

    # Find questions that fail across all models
    question_hr = detailed.groupby('question_id')['hit_at_5'].mean()
    failed_questions = question_hr[question_hr == 0].index.tolist()

    analysis = []
    for qid in failed_questions:
        q = qa_dict[qid]
        # Get retrieved pages for this question
        q_data = detailed[detailed['question_id'] == qid].iloc[0]

        analysis.append({
            'id': qid,
            'question': q['question'],
            'answer': q['answer'],
            'expected_page': q['source_page'],
            'retrieved_pages': q_data['retrieved_pages'],
            'top_score': q_data['top_score']
        })

    with open(output_dir / 'failed_questions_analysis.json', 'w') as f:
        json.dump(analysis, f, indent=2)

    print(f"✓ Saved: failed_questions_analysis.json ({len(failed_questions)} always-failing questions)")
    return analysis


def main():
    results_dir = Path('/mnt/data/voice-rag/experiments/results')
    output_dir = Path('/mnt/data/voice-rag/experiments/figures')
    qa_file = Path('/mnt/data/voice-rag/elte/elte_qa_50_unique.json')

    output_dir.mkdir(exist_ok=True)

    print("Loading experiment results...")
    summary, detailed = load_results(results_dir)

    print(f"\nGenerating thesis figures...")
    print("=" * 50)

    fig1_asr_accuracy(summary, output_dir)
    fig2_hit_rate(summary, output_dir)
    fig3_latency(summary, output_dir)
    fig4_error_cascade_analysis(detailed, output_dir)
    fig5_question_difficulty(detailed, output_dir)
    fig6_model_comparison_radar(summary, output_dir)
    fig7_retrieval_score_distribution(detailed, output_dir)

    print("\nGenerating supplementary materials...")
    print("=" * 50)
    generate_summary_table(summary, output_dir)
    failed_analysis = analyze_failed_questions(detailed, qa_file, output_dir)

    print(f"\n{'=' * 50}")
    print("KEY FINDINGS:")
    print("=" * 50)

    # Calculate key statistics
    always_fail = (detailed.groupby('question_id')['hit_at_5'].mean() == 0).sum()
    always_pass = (detailed.groupby('question_id')['hit_at_5'].mean() == 1).sum()

    print(f"• ASR Performance: WER ranges from {min(r['avg_wer'] for r in summary['results'])*100:.2f}% to {max(r['avg_wer'] for r in summary['results'])*100:.2f}%")
    print(f"• Retrieval Performance: HR@5 = {summary['results'][0]['hr_at_5']*100:.0f}% (consistent across models)")
    print(f"• Questions always failing: {always_fail}/50 ({always_fail/50*100:.0f}%)")
    print(f"• Questions always succeeding: {always_pass}/50 ({always_pass/50*100:.0f}%)")
    print(f"• Latency range: {min(r['total_latency_ms'] for r in summary['results']):.0f}ms - {max(r['total_latency_ms'] for r in summary['results']):.0f}ms")

    print(f"\n✓ All figures saved to: {output_dir}")


if __name__ == '__main__':
    main()
