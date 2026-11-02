"""Plot the supplied YOCO-MoE I2_S, 12-thread CPU prefix-cache results."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


# Source: supplied console output, checked against:
# /data2/huangxin/yoco_moe_cache_experiments/runs/sweep.al3y8efh/summary.tsv
# CPU, threads=12, NUMA=0, n=1 per mode, warmup=1; performance-only, no correctness checks.
# Each metric has recompute, DRAM, SSD columns, in that order.
# Metrics: Prefill latency (ms), Prefill eval (tokens/s), Effective prompt (tokens/s).
# This run does not sample tokens: latency is prefill latency, not TTFT.
# Only the supplied pp128-pp8192 results are included. All reported ± values are 0.00.
TABLE = """
pp128   710.11±0.00   33.60±0.00 52.26±0.00  180.48±0.00 31.31±0.00 33.36±0.00 180.25±0.00 3809.52±0.00  2449.17±0.00
pp256   1225.36±0.00  38.44±0.00 69.95±0.00  209.07±0.00 27.73±0.00 33.15±0.00 208.92±0.00 6660.20±0.00  3659.97±0.00
pp512   2612.82±0.00  36.97±0.00 113.80±0.00 196.09±0.00 30.95±0.00 29.28±0.00 195.96±0.00 13847.70±0.00 4498.98±0.00
pp1024  5631.76±0.00  45.12±0.00 123.97±0.00 181.94±0.00 26.19±0.00 28.74±0.00 181.83±0.00 22693.99±0.00 8260.12±0.00
pp2048  11417.19±0.00 53.97±0.00 147.61±0.00 179.49±0.00 23.59±0.00 24.74±0.00 179.38±0.00 37943.75±0.00 13874.34±0.00
pp4096  26412.80±0.00 83.23±0.00 201.84±0.00 155.16±0.00 16.03±0.00 23.21±0.00 155.08±0.00 49212.56±0.00 20293.12±0.00
pp8192  61957.94±0.00 95.58±0.00 303.90±0.00 132.28±0.00 17.67±0.00 14.49±0.00 132.22±0.00 85709.81±0.00 26956.37±0.00
"""

rows = [line.split() for line in TABLE.strip().splitlines()]
pp_tasks = [row[0] for row in rows]
# Axes: prompt, metric, storage medium, (mean, reported uncertainty).
data = np.array([
    [[float(value) for value in cell.split('±')] for cell in row[1:]]
    for row in rows
]).reshape(len(rows), 3, 3, 2)

media = ['recompute', 'DRAM', 'SSD (io-uring + o_direct)']
metrics = [
    ('Prefill latency', 'ms', 'lower is better'),
    ('Prefill eval', 'tokens/s', 'compute-only throughput'),
    ('Effective prompt', 'tokens/s', 'higher is better'),
]
# Keep the reference's blue/orange/green family; darker green improves separation.
colors = ['#4472C4', '#ED7D31', '#548235']
speedup_colors = ['#9B59B6', '#E74C3C']
context_groups = [range(0, 3), range(3, 5), range(5, 7)]


def draw_speedup_bracket(ax, x_pos, y_base, y_top, ratio, color, width=0.20,
                         label_fraction=0.5):
    """Use the same dashed brackets and boxed ratios as the reference plot."""
    ax.plot([x_pos - width / 2, x_pos + width / 2], [y_base, y_base],
            linestyle='--', color=color, linewidth=1.0, alpha=0.8)
    ax.plot([x_pos - width / 2, x_pos + width / 2], [y_top, y_top],
            linestyle='--', color=color, linewidth=1.0, alpha=0.8)
    ax.plot([x_pos, x_pos], [y_base, y_top],
            linestyle='--', color=color, linewidth=0.8, alpha=0.6)
    # Ratios below 0.1 must not round to a misleading "0.0x".
    label = f'{ratio:.3f}x' if ratio < 0.1 else f'{ratio:.2f}x'
    y_label = y_base + (y_top - y_base) * label_fraction
    ax.text(x_pos, y_label, label, ha='center', va='center',
            fontsize=7, color='#222222', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                      edgecolor=color, alpha=0.95, linewidth=0.5))


def plot_kvcache(save_path):
    fig, axes = plt.subplots(3, 3, figsize=(25, 14))
    fig.suptitle('YOCO-MoE-30B-A3B-V3 I2_S - CPU KV Cache Performance (Threads=12, NUMA=0)',
                 fontsize=17, fontweight='bold', y=0.985)

    for metric_idx, (name, unit, direction) in enumerate(metrics):
        for group_idx, indices in enumerate(context_groups):
            ax = axes[metric_idx, group_idx]
            indices = list(indices)
            values = data[indices, metric_idx, :, 0]
            errors = data[indices, metric_idx, :, 1]
            x = np.arange(len(indices))
            step = 0.24
            width = 0.20
            for medium_idx, (medium, color) in enumerate(zip(media, colors)):
                ax.bar(x + (medium_idx - 1) * step, values[:, medium_idx],
                       width, yerr=errors[:, medium_idx], label=medium,
                       color=color, edgecolor='black', linewidth=0.5,
                       error_kw=dict(ecolor='#333333', elinewidth=0.7,
                                     capsize=2, capthick=0.7))

            for i in range(len(indices)):
                baseline = values[i, 0]
                for cache_idx in (1, 2):
                    cached = values[i, cache_idx]
                    ratio = baseline / cached if metric_idx == 0 else cached / baseline
                    draw_speedup_bracket(
                        ax, x[i] + (-0.12 if cache_idx == 1 else 0.12),
                        baseline, cached, ratio, speedup_colors[cache_idx - 1],
                        label_fraction=(0.44 if cache_idx == 1 else 0.56)
                        if metric_idx == 1 else 0.5,
                    )

            ax.set_title(f'Threads=12 ({name}) | {pp_tasks[indices[0]]} - {pp_tasks[indices[-1]]}',
                         fontsize=11)
            ax.set_xticks(x)
            ax.set_xticklabels([pp_tasks[i] for i in indices], fontsize=9)
            ax.tick_params(axis='y', labelsize=9)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
            ax.set_axisbelow(True)
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_ylim(0, np.max(values + errors) * 1.24)
            ax.set_xlim(-0.65, len(indices) - 0.35)
            if group_idx == 0:
                ax.set_ylabel(f'{name} ({unit})\n{direction}', fontsize=10)
                ax.legend(fontsize=8, loc='upper left', framealpha=0.95)
            if metric_idx == 2:
                ax.set_xlabel('Prompt length (tokens)', fontsize=9)

    fig.legend(handles=[
        Line2D([0], [0], linestyle='--', color=speedup_colors[0],
               linewidth=1.5, label='DRAM vs recompute'),
        Line2D([0], [0], linestyle='--', color=speedup_colors[1],
               linewidth=1.5, label='SSD vs recompute'),
    ], loc='upper right', fontsize=9, framealpha=0.9)
    fig.text(0.5, 0.952,
             'Latency speedup = recompute / cache   |   Throughput ratio = cache / recompute   |   Prefill eval: compute-only, NOT end-to-end speedup',
             ha='center', fontsize=10, color='#333333')
    fig.text(0.5, 0.027,
             'Performance-only: logits/token correctness NOT checked. n=1, warmup=1; reported ±0.00 is not an estimate of measurement variability.',
             ha='center', fontsize=9, color='#333333')
    fig.text(0.5, 0.010,
             'Source: sweep.al3y8efh (supplied pp128-pp8192). Longer prompts omitted. Linear y-axes start at zero and scale independently.',
             ha='center', fontsize=9, color='#333333')
    fig.tight_layout(rect=[0, 0.045, 1, 0.975], h_pad=2.3, w_pad=2.5)
    fig.savefig(save_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {save_path}')


def save_data(save_path):
    """Keep the supplied values and measurement count alongside the static image."""
    with save_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['prompt', 'threads', 'n', 'metric', 'unit', 'storage', 'mean', 'reported_pm'])
        for prompt_idx, prompt in enumerate(pp_tasks):
            for metric_idx, (name, unit, _) in enumerate(metrics):
                for medium_idx, medium in enumerate(media):
                    mean, error = data[prompt_idx, metric_idx, medium_idx]
                    writer.writerow([prompt, 12, 1, name, unit, medium, f'{mean:.2f}', f'{error:.2f}'])
    print(f'Saved {save_path}')


if __name__ == '__main__':
    output_dir = Path(__file__).resolve().parent
    plot_kvcache(output_dir / 'kvcache_yoco_moe_i2_s_t12.png')
    save_data(output_dir / 'kvcache_yoco_moe_i2_s_t12.csv')
