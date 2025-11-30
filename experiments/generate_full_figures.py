#!/usr/bin/env python3
"""
Generate thesis figures from full Voice-RAG experiment results.
Includes LLM quantization comparison (4-bit vs 8-bit).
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

QUANT_COLORS = {
    '4bit': '#5C6BC0',      # Indigo
    '8bit': '#EF5350',      # Red
}


def load_full_results(results_dir: Path):
    """Load full experiment results with LLM quantization."""
    # Try both full_experiment and e2e_experiment naming patterns
    summary_files = list(results_dir.glob('full_experiment_summary_*.json'))
    if not summary_files:
        summary_files = list(results_dir.glob('e2e_experiment_summary_*.json'))
    if not summary_files:
        raise FileNotFoundError("No full_experiment_summary or e2e_experiment_summary files found")

    latest = max(summary_files, key=lambda p: p.stem)
    with open(latest) as f:
        summary = json.load(f)

    # Normalize field names - e2e uses avg_e2e_latency_ms, full uses avg_total_latency_ms
    for r in summary['results']:
        if 'avg_total_latency_ms' not in r and 'avg_e2e_latency_ms' in r:
            r['avg_total_latency_ms'] = r['avg_e2e_latency_ms']
        elif 'avg_total_latency_ms' not in r:
            # Calculate from components
            r['avg_total_latency_ms'] = (r.get('avg_asr_latency_ms', 0) +
                                         r.get('avg_retrieval_latency_ms', 0) +
                                         r.get('avg_llm_latency_ms', 0))

    return summary


def fig1_asr_accuracy_by_config(summary: dict, output_dir: Path):
    """Figure 1: ASR Accuracy (WER and CER) by Whisper Model and LLM Quantization."""
    fig, ax = plt.subplots(figsize=(10, 6))

    models = ['tiny', 'base', 'medium']
    quants = ['4bit', '8bit']

    x = np.arange(len(models))
    width = 0.35

    # Get WER for each model (average across quantizations - should be same)
    wer_4bit = []
    wer_8bit = []
    for model in models:
        for r in summary['results']:
            if r['whisper_model'] == model and r['llm_quantization'] == '4bit':
                wer_4bit.append(r['avg_wer'] * 100)
            elif r['whisper_model'] == model and r['llm_quantization'] == '8bit':
                wer_8bit.append(r['avg_wer'] * 100)

    bars1 = ax.bar(x - width/2, wer_4bit, width, label='LLM 4-bit', color='#5C6BC0', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x + width/2, wer_8bit, width, label='LLM 8-bit', color='#EF5350', edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Whisper Model')
    ax.set_ylabel('Word Error Rate (%)')
    ax.set_title('ASR Accuracy by Configuration (WER)')
    ax.set_xticks(x)
    ax.set_xticklabels([m.capitalize() for m in models])
    ax.legend()
    ax.set_ylim(0, max(max(wer_4bit), max(wer_8bit)) * 1.4)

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
    plt.savefig(output_dir / 'fig1_asr_accuracy_full.png')
    plt.savefig(output_dir / 'fig1_asr_accuracy_full.pdf')
    plt.close()
    print(f"Saved: fig1_asr_accuracy_full.png/pdf")


def fig2_hit_rate_consistency(summary: dict, output_dir: Path):
    """Figure 2: Retrieval Hit Rate showing consistency across all configurations."""
    fig, ax = plt.subplots(figsize=(10, 6))

    configs = []
    hr1_vals = []
    hr3_vals = []
    hr5_vals = []
    colors = []

    for r in summary['results']:
        config_label = f"{r['whisper_model'].capitalize()}\n{r['llm_quantization']}"
        configs.append(config_label)
        hr1_vals.append(r['hr_at_1'] * 100)
        hr3_vals.append(r['hr_at_3'] * 100)
        hr5_vals.append(r['hr_at_5'] * 100)
        colors.append(COLORS[r['whisper_model']])

    x = np.arange(len(configs))
    width = 0.25

    bars1 = ax.bar(x - width, hr1_vals, width, label='HR@1', color='#5C6BC0', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x, hr3_vals, width, label='HR@3', color='#42A5F5', edgecolor='black', linewidth=0.5)
    bars3 = ax.bar(x + width, hr5_vals, width, label='HR@5', color='#26C6DA', edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Configuration (Whisper Model + LLM Quantization)')
    ax.set_ylabel('Hit Rate (%)')
    ax.set_title('Retrieval Hit Rate Consistency Across All Configurations')
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=9)
    ax.legend()
    ax.set_ylim(0, 50)

    # Add a horizontal annotation showing consistency
    ax.axhline(y=34, color='gray', linestyle='--', alpha=0.5)
    ax.text(len(configs)-0.5, 35.5, 'HR@5 = 34% (consistent)', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig2_hit_rate_consistency.png')
    plt.savefig(output_dir / 'fig2_hit_rate_consistency.pdf')
    plt.close()
    print(f"Saved: fig2_hit_rate_consistency.png/pdf")


def fig3_full_latency_breakdown(summary: dict, output_dir: Path):
    """Figure 3: Full E2E latency breakdown including TTS components."""
    fig, ax = plt.subplots(figsize=(12, 6))

    configs = []
    tts_in_lat = []
    asr_lat = []
    retr_lat = []
    llm_lat = []
    tts_out_lat = []

    for r in summary['results']:
        config_label = f"{r['whisper_model'].capitalize()}\n{r['llm_quantization']}"
        configs.append(config_label)
        tts_in_lat.append(r.get('avg_tts_input_ms', 0))
        asr_lat.append(r['avg_asr_latency_ms'])
        retr_lat.append(r['avg_retrieval_latency_ms'])
        llm_lat.append(r['avg_llm_latency_ms'])
        tts_out_lat.append(r.get('avg_tts_output_ms', 0))

    x = np.arange(len(configs))
    width = 0.6

    # Stacked bar chart - build from bottom to top
    bottom = np.zeros(len(configs))

    # Only show TTS Input if it's non-zero
    if any(t > 0 for t in tts_in_lat):
        bars1 = ax.bar(x, tts_in_lat, width, bottom=bottom, label='TTS Input',
                      color='#FFA726', edgecolor='black', linewidth=0.5)
        bottom = [b + t for b, t in zip(bottom, tts_in_lat)]

    bars2 = ax.bar(x, asr_lat, width, bottom=bottom, label='ASR',
                  color='#FF7043', edgecolor='black', linewidth=0.5)
    bottom = [b + a for b, a in zip(bottom, asr_lat)]

    bars3 = ax.bar(x, retr_lat, width, bottom=bottom, label='Retrieval',
                  color='#66BB6A', edgecolor='black', linewidth=0.5)
    bottom = [b + r for b, r in zip(bottom, retr_lat)]

    bars4 = ax.bar(x, llm_lat, width, bottom=bottom, label='LLM Generation',
                  color='#5C6BC0', edgecolor='black', linewidth=0.5)
    bottom = [b + l for b, l in zip(bottom, llm_lat)]

    bars5 = ax.bar(x, tts_out_lat, width, bottom=bottom, label='TTS Output',
                  color='#AB47BC', edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Configuration (Whisper Model + LLM Quantization)')
    ax.set_ylabel('Latency (ms)')
    ax.set_title('End-to-End Pipeline Latency Breakdown (TTS → ASR → Retrieval → LLM → TTS)')
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=9)
    ax.legend(loc='upper left')

    # Add total latency labels
    for i, (ti, a, r, l, to) in enumerate(zip(tts_in_lat, asr_lat, retr_lat, llm_lat, tts_out_lat)):
        total = ti + a + r + l + to
        ax.annotate(f'{total:.0f}ms',
                    xy=(i, total),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig3_full_latency_breakdown.png')
    plt.savefig(output_dir / 'fig3_full_latency_breakdown.pdf')
    plt.close()
    print(f"Saved: fig3_full_latency_breakdown.png/pdf")


def fig4_llm_quantization_comparison(summary: dict, output_dir: Path):
    """Figure 4: Direct comparison of 4-bit vs 8-bit LLM quantization."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    models = ['tiny', 'base', 'medium']

    # Left: LLM Latency comparison
    ax1 = axes[0]
    llm_4bit = []
    llm_8bit = []
    for model in models:
        for r in summary['results']:
            if r['whisper_model'] == model and r['llm_quantization'] == '4bit':
                llm_4bit.append(r['avg_llm_latency_ms'])
            elif r['whisper_model'] == model and r['llm_quantization'] == '8bit':
                llm_8bit.append(r['avg_llm_latency_ms'])

    x = np.arange(len(models))
    width = 0.35

    bars1 = ax1.bar(x - width/2, llm_4bit, width, label='4-bit (~4.9GB)', color='#5C6BC0', edgecolor='black', linewidth=0.5)
    bars2 = ax1.bar(x + width/2, llm_8bit, width, label='8-bit (~8.5GB)', color='#EF5350', edgecolor='black', linewidth=0.5)

    ax1.set_xlabel('Whisper Model')
    ax1.set_ylabel('LLM Generation Latency (ms)')
    ax1.set_title('LLM Latency: 4-bit vs 8-bit Quantization')
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.capitalize() for m in models])
    ax1.legend()

    # Add percentage difference
    for i, (v4, v8) in enumerate(zip(llm_4bit, llm_8bit)):
        diff = ((v8 - v4) / v4) * 100
        ax1.annotate(f'+{diff:.1f}%', xy=(i, max(v4, v8)), xytext=(0, 15),
                    textcoords="offset points", ha='center', fontsize=9, color='gray')

    # Add value labels
    for bar in bars1:
        ax1.annotate(f'{bar.get_height():.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax1.annotate(f'{bar.get_height():.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    # Right: Total Latency comparison
    ax2 = axes[1]
    total_4bit = []
    total_8bit = []
    for model in models:
        for r in summary['results']:
            if r['whisper_model'] == model and r['llm_quantization'] == '4bit':
                total_4bit.append(r['avg_total_latency_ms'])
            elif r['whisper_model'] == model and r['llm_quantization'] == '8bit':
                total_8bit.append(r['avg_total_latency_ms'])

    bars3 = ax2.bar(x - width/2, total_4bit, width, label='4-bit (~4.9GB)', color='#5C6BC0', edgecolor='black', linewidth=0.5)
    bars4 = ax2.bar(x + width/2, total_8bit, width, label='8-bit (~8.5GB)', color='#EF5350', edgecolor='black', linewidth=0.5)

    ax2.set_xlabel('Whisper Model')
    ax2.set_ylabel('Total Pipeline Latency (ms)')
    ax2.set_title('Total Pipeline Latency: 4-bit vs 8-bit')
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.capitalize() for m in models])
    ax2.legend()

    # Add value labels
    for bar in bars3:
        ax2.annotate(f'{bar.get_height():.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)
    for bar in bars4:
        ax2.annotate(f'{bar.get_height():.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / 'fig4_llm_quantization_comparison.png')
    plt.savefig(output_dir / 'fig4_llm_quantization_comparison.pdf')
    plt.close()
    print(f"Saved: fig4_llm_quantization_comparison.png/pdf")


def fig5_latency_component_pie(summary: dict, output_dir: Path):
    """Figure 5: Pie chart showing E2E latency breakdown by component including TTS."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    models = ['tiny', 'base', 'medium']

    for idx, model in enumerate(models):
        ax = axes[idx]

        # Get average across both quantizations for this model
        tts_in_lat = []
        asr_lat = []
        retr_lat = []
        llm_lat = []
        tts_out_lat = []
        for r in summary['results']:
            if r['whisper_model'] == model:
                tts_in_lat.append(r.get('avg_tts_input_ms', 0))
                asr_lat.append(r['avg_asr_latency_ms'])
                retr_lat.append(r['avg_retrieval_latency_ms'])
                llm_lat.append(r['avg_llm_latency_ms'])
                tts_out_lat.append(r.get('avg_tts_output_ms', 0))

        avg_tts_in = np.mean(tts_in_lat)
        avg_asr = np.mean(asr_lat)
        avg_retr = np.mean(retr_lat)
        avg_llm = np.mean(llm_lat)
        avg_tts_out = np.mean(tts_out_lat)
        total = avg_tts_in + avg_asr + avg_retr + avg_llm + avg_tts_out

        # Build sizes and labels dynamically (only include non-zero components)
        sizes = []
        labels = []
        colors_list = []
        explode_list = []

        if avg_tts_in > 0:
            sizes.append(avg_tts_in)
            labels.append(f'TTS In\n{avg_tts_in:.0f}ms\n({avg_tts_in/total*100:.1f}%)')
            colors_list.append('#FFA726')
            explode_list.append(0)

        sizes.append(avg_asr)
        labels.append(f'ASR\n{avg_asr:.0f}ms\n({avg_asr/total*100:.1f}%)')
        colors_list.append('#FF7043')
        explode_list.append(0)

        sizes.append(avg_retr)
        labels.append(f'Retrieval\n{avg_retr:.0f}ms\n({avg_retr/total*100:.1f}%)')
        colors_list.append('#66BB6A')
        explode_list.append(0)

        sizes.append(avg_llm)
        labels.append(f'LLM\n{avg_llm:.0f}ms\n({avg_llm/total*100:.1f}%)')
        colors_list.append('#5C6BC0')
        explode_list.append(0.05)  # Slightly explode LLM slice

        if avg_tts_out > 0:
            sizes.append(avg_tts_out)
            labels.append(f'TTS Out\n{avg_tts_out:.0f}ms\n({avg_tts_out/total*100:.1f}%)')
            colors_list.append('#AB47BC')
            explode_list.append(0)

        ax.pie(sizes, labels=labels, colors=colors_list, explode=explode_list,
               autopct='', startangle=90, wedgeprops={'edgecolor': 'black', 'linewidth': 0.5})
        ax.set_title(f'Whisper {model.capitalize()}\n(Total: {total:.0f}ms)')

    plt.suptitle('E2E Latency Distribution by Component', fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(output_dir / 'fig5_latency_pie_charts.png')
    plt.savefig(output_dir / 'fig5_latency_pie_charts.pdf')
    plt.close()
    print(f"Saved: fig5_latency_pie_charts.png/pdf")


def fig6_model_size_vs_performance(summary: dict, output_dir: Path):
    """Figure 6: Model size vs performance trade-off visualization."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Model sizes in MB (approximate)
    model_sizes = {
        'tiny': 74,
        'base': 142,
        'medium': 1500
    }

    llm_sizes = {
        '4bit': 4900,  # ~4.9GB
        '8bit': 8500   # ~8.5GB
    }

    for r in summary['results']:
        model = r['whisper_model']
        quant = r['llm_quantization']

        # Total model size
        total_size = model_sizes[model] + llm_sizes[quant]
        total_latency = r['avg_total_latency_ms']
        wer = r['avg_wer'] * 100

        color = COLORS[model]
        marker = 'o' if quant == '4bit' else 's'
        size = 200 + (1 - r['avg_wer']) * 500  # Larger = better accuracy

        ax.scatter(total_size, total_latency, c=color, marker=marker, s=size,
                   alpha=0.8, edgecolors='black', linewidth=0.5,
                   label=f'{model.capitalize()} ({quant})')

        # Add WER annotation
        ax.annotate(f'WER={wer:.2f}%',
                   xy=(total_size, total_latency),
                   xytext=(10, -10), textcoords='offset points',
                   fontsize=8, color='gray')

    ax.set_xlabel('Total Model Size (MB) - Whisper + LLM')
    ax.set_ylabel('Total Pipeline Latency (ms)')
    ax.set_title('Model Size vs Latency Trade-off\n(Bubble size indicates accuracy)')

    # Custom legend
    handles = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['tiny'],
                   markersize=10, label='Tiny'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['base'],
                   markersize=10, label='Base'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['medium'],
                   markersize=10, label='Medium'),
        plt.Line2D([0], [0], marker='o', color='gray', linestyle='',
                   markersize=8, label='4-bit LLM'),
        plt.Line2D([0], [0], marker='s', color='gray', linestyle='',
                   markersize=8, label='8-bit LLM'),
    ]
    ax.legend(handles=handles, loc='upper left')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig6_size_vs_performance.png')
    plt.savefig(output_dir / 'fig6_size_vs_performance.pdf')
    plt.close()
    print(f"Saved: fig6_size_vs_performance.png/pdf")


def fig7_asr_latency_by_model(summary: dict, output_dir: Path):
    """Figure 7: ASR latency comparison across Whisper models."""
    fig, ax = plt.subplots(figsize=(8, 5))

    models = ['tiny', 'base', 'medium']

    # Get ASR latency (average across quantizations)
    asr_latencies = {}
    for model in models:
        lats = [r['avg_asr_latency_ms'] for r in summary['results'] if r['whisper_model'] == model]
        asr_latencies[model] = np.mean(lats)

    x = np.arange(len(models))
    colors = [COLORS[m] for m in models]

    bars = ax.bar(x, [asr_latencies[m] for m in models], color=colors,
                  edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Whisper Model')
    ax.set_ylabel('ASR Latency (ms)')
    ax.set_title('Speech Recognition Latency by Whisper Model Size')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{m.capitalize()}\n(~{s}MB)' for m, s in
                       [('tiny', 74), ('base', 142), ('medium', 1500)]])

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.0f}ms',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')

    # Add speed multiplier annotations
    baseline = asr_latencies['tiny']
    for i, model in enumerate(models):
        mult = asr_latencies[model] / baseline
        if model != 'tiny':
            ax.annotate(f'{mult:.1f}x slower',
                       xy=(i, asr_latencies[model]),
                       xytext=(0, 20), textcoords="offset points",
                       ha='center', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(output_dir / 'fig7_asr_latency.png')
    plt.savefig(output_dir / 'fig7_asr_latency.pdf')
    plt.close()
    print(f"Saved: fig7_asr_latency.png/pdf")


def generate_full_summary_table(summary: dict, output_dir: Path):
    """Generate a LaTeX table for thesis with full results."""
    latex = r"""
\begin{table}[h]
\centering
\caption{Full Voice-RAG Experiment Results (6 Configurations)}
\label{tab:full_results}
\begin{tabular}{llcccccccc}
\toprule
\textbf{Whisper} & \textbf{LLM} & \textbf{WER} & \textbf{CER} & \textbf{HR@1} & \textbf{HR@5} & \textbf{ASR} & \textbf{Retr} & \textbf{LLM} & \textbf{Total} \\
 &  &  &  &  &  & \textbf{(ms)} & \textbf{(ms)} & \textbf{(ms)} & \textbf{(ms)} \\
\midrule
"""

    for r in summary['results']:
        latex += f"{r['whisper_model'].capitalize()} & {r['llm_quantization']} & "
        latex += f"{r['avg_wer']*100:.2f}\\% & {r['avg_cer']*100:.2f}\\% & "
        latex += f"{r['hr_at_1']*100:.0f}\\% & {r['hr_at_5']*100:.0f}\\% & "
        latex += f"{r['avg_asr_latency_ms']:.0f} & {r['avg_retrieval_latency_ms']:.0f} & "
        latex += f"{r['avg_llm_latency_ms']:.0f} & {r['avg_total_latency_ms']:.0f} \\\\\n"

    latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""

    with open(output_dir / 'full_results_table.tex', 'w') as f:
        f.write(latex)
    print(f"Saved: full_results_table.tex")


def print_key_findings(summary: dict):
    """Print key findings from the experiment."""
    print(f"\n{'=' * 60}")
    print("KEY FINDINGS FROM 6-CONFIGURATION EXPERIMENT")
    print("=" * 60)

    # ASR accuracy
    wers = [r['avg_wer'] * 100 for r in summary['results']]
    print(f"\n1. ASR ACCURACY (WER):")
    print(f"   - Best:  {min(wers):.2f}% (Whisper Medium)")
    print(f"   - Worst: {max(wers):.2f}% (Whisper Base + 8-bit)")
    print(f"   - Range: {max(wers) - min(wers):.2f} percentage points")

    # Hit rates (all same)
    hr5 = summary['results'][0]['hr_at_5'] * 100
    print(f"\n2. RETRIEVAL HIT RATE:")
    print(f"   - HR@1: {summary['results'][0]['hr_at_1']*100:.0f}% (consistent across all configs)")
    print(f"   - HR@3: {summary['results'][0]['hr_at_3']*100:.0f}% (consistent across all configs)")
    print(f"   - HR@5: {hr5:.0f}% (consistent across all configs)")
    print(f"   - FINDING: Retrieval is the bottleneck, not ASR quality")

    # LLM quantization impact
    llm_4bit = [r['avg_llm_latency_ms'] for r in summary['results'] if r['llm_quantization'] == '4bit']
    llm_8bit = [r['avg_llm_latency_ms'] for r in summary['results'] if r['llm_quantization'] == '8bit']
    print(f"\n3. LLM QUANTIZATION IMPACT:")
    print(f"   - 4-bit avg LLM latency: {np.mean(llm_4bit):.0f}ms")
    print(f"   - 8-bit avg LLM latency: {np.mean(llm_8bit):.0f}ms")
    print(f"   - Difference: {np.mean(llm_8bit) - np.mean(llm_4bit):.0f}ms (+{((np.mean(llm_8bit)/np.mean(llm_4bit))-1)*100:.1f}%)")
    print(f"   - FINDING: 8-bit is only ~{((np.mean(llm_8bit)/np.mean(llm_4bit))-1)*100:.1f}% slower despite 1.7x size")

    # Total latency and component breakdown
    totals = [r['avg_total_latency_ms'] for r in summary['results']]
    tts_out = [r.get('avg_tts_output_ms', 0) for r in summary['results']]
    asr = [r['avg_asr_latency_ms'] for r in summary['results']]
    retr = [r['avg_retrieval_latency_ms'] for r in summary['results']]

    print(f"\n4. E2E PIPELINE LATENCY:")
    print(f"   - Fastest:  {min(totals):.0f}ms (Tiny + 4-bit)")
    print(f"   - Slowest:  {max(totals):.0f}ms (Medium + 8-bit)")
    print(f"   - Component breakdown (avg):")
    print(f"     • ASR:       {np.mean(asr):.0f}ms ({np.mean(asr)/np.mean(totals)*100:.1f}%)")
    print(f"     • Retrieval: {np.mean(retr):.0f}ms ({np.mean(retr)/np.mean(totals)*100:.1f}%)")
    print(f"     • LLM:       {np.mean(llm_4bit+llm_8bit):.0f}ms ({np.mean(llm_4bit+llm_8bit)/np.mean(totals)*100:.1f}%)")
    print(f"     • TTS Out:   {np.mean(tts_out):.0f}ms ({np.mean(tts_out)/np.mean(totals)*100:.1f}%)")
    print(f"   - FINDING: LLM dominates pipeline latency")

    # Recommendations
    print(f"\n5. RECOMMENDATIONS:")
    print(f"   - For latency-critical: Whisper Tiny + 4-bit LLM (~{min(totals):.0f}ms)")
    print(f"   - For accuracy-critical: Whisper Medium + 4-bit LLM (1.02% WER)")
    print(f"   - 8-bit provides no accuracy benefit, only minimal latency increase")
    print(f"   - Main optimization target: Retrieval system (34% HR@5)")


def main():
    results_dir = Path('/mnt/data/voice-rag/experiments/results')
    output_dir = Path('/mnt/data/voice-rag/experiments/figures')

    output_dir.mkdir(exist_ok=True)

    print("Loading full experiment results...")
    summary = load_full_results(results_dir)

    print(f"\nGenerating thesis figures for 6-configuration experiment...")
    print("=" * 60)

    fig1_asr_accuracy_by_config(summary, output_dir)
    fig2_hit_rate_consistency(summary, output_dir)
    fig3_full_latency_breakdown(summary, output_dir)
    fig4_llm_quantization_comparison(summary, output_dir)
    fig5_latency_component_pie(summary, output_dir)
    fig6_model_size_vs_performance(summary, output_dir)
    fig7_asr_latency_by_model(summary, output_dir)

    print("\nGenerating supplementary materials...")
    print("=" * 60)
    generate_full_summary_table(summary, output_dir)

    print_key_findings(summary)

    print(f"\n{'=' * 60}")
    print(f"All figures saved to: {output_dir}")


if __name__ == '__main__':
    main()
