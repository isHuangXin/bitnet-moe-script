"""Plot the section 2.4, 8-thread Q4_0 KV-cache results in the reference style."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


# Data: supplied Q4_0 table, checked against the following PDF (not the BitNet PDF).
# Source: benchmark_script/v10：Agent长程任务-CPU长上下文推理.pdf, section 2.4, pp. 10-11.
# Each metric has recompute, DRAM, SSD columns, in that order.
# Metrics: TTFT (ms), Prefill eval (tokens/s), Effective prompt (tokens/s).
# Preserve the source's prompt labels and reported ± values; pp262144 is missing.
TABLE = """
pp128    113.54±0.15    23.42±7.19    261.49±2.58     1137.09±1.47 107.66±0.48 102.99±7.59 1136.16±1.51 6020.66±1618.91    491.17±4.83
pp256    143.18±0.05    23.71±7.10    267.22±0.99     1800.16±0.53 107.45±0.58 105.79±2.67 1798.82±0.57 11852.15±3126.75   961.13±3.61
pp512    195.11±0.04    24.77±7.87    289.10±1.89     2637.53±0.38 107.20±0.16 103.05±7.09 2635.81±0.42 22822.16±6318.57   1776.36±11.65
pp1024   374.92±0.83    27.52±9.29    332.58±9.98     2738.83±5.93 103.47±3.61 103.90±2.21 2737.53±5.95 41251.49±11991.14  3090.98±92.84
pp2048   740.12±0.79    38.34±11.28   407.97±6.08     2773.46±1.64 103.81±0.69 95.79±6.26  2772.41±1.68 59069.02±21519.99  5035.31±77.84
pp4096   1474.94±1.43   47.61±15.81   551.61±3.37     2780.51±1.81 101.79±3.88 101.48±3.66 2779.73±1.91 96816.64±40667.02  7437.54±45.33
pp8192   2958.71±0.74   66.97±23.63   848.74±5.96     2770.49±0.40 100.12±3.77 101.61±0.97 2769.84±0.40 139207.58±62314.03 9665.97±71.55
pp16384  5984.47±0.47   119.25±19.30  1645.16±149.60  2738.77±0.22 101.02±0.69 97.62±2.70  2738.16±0.22 141568.83±26087.65 10023.80±953.46
pp32768  12293.29±0.50  200.10±48.04  2626.79±22.50   2666.34±0.07 97.55±0.66  95.79±3.96  2665.76±0.07 172511.56±48084.12 12480.48±107.54
pp65535  26034.35±0.11  424.66±4.11   5191.61±316.89  2517.99±0.00 88.49±3.63  86.37±0.46  2517.41±0.01 154756.01±1465.86  12656.58±746.39
pp131077 57708.56±0.00  814.26±0.00   9863.16±0.00    2271.94±0.00 67.97±0.00  63.28±0.00  2271.42±0.00 161289.59±0.00     13290.76±0.00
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
    ('TTFT', 'ms', 'lower is better'),
    ('Prefill eval', 'tokens/s', 'compute-only throughput'),
    ('Effective prompt', 'tokens/s', 'higher is better'),
]
# Keep the reference's blue/orange/green family; darker green improves separation.
colors = ['#4472C4', '#ED7D31', '#548235']
speedup_colors = ['#9B59B6', '#E74C3C']
context_groups = [range(0, 4), range(4, 8), range(8, 11)]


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
    fig.suptitle('Qwen3.6-35B-A3B Q4_0.gguf - KV Cache Performance (Thread=8)',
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

            ax.set_title(f'Thread=8 ({name}) | {pp_tasks[indices[0]]} - {pp_tasks[indices[-1]]}',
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
             'TTFT speedup = recompute / cache   |   Throughput ratio = cache / recompute   |   Prefill eval: compute-only, NOT end-to-end speedup',
             ha='center', fontsize=10, color='#333333')
    fig.text(0.5, 0.027,
             'Bars: reported means; error bars: reported ± values. Linear y-axes start at zero and scale independently by panel.',
             ha='center', fontsize=9, color='#333333')
    fig.text(0.5, 0.010,
             'Source: benchmark PDF, section 2.4, pp. 10-11 (8 threads). pp262144: no data, omitted. pp65535 / pp131077: source labels preserved.',
             ha='center', fontsize=9, color='#333333')
    fig.tight_layout(rect=[0, 0.045, 1, 0.975], h_pad=2.3, w_pad=2.5)
    fig.savefig(save_path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved {save_path}')


def save_data(save_path):
    """Keep an exact, readable table alongside the static image."""
    with save_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['prompt', 'threads', 'metric', 'unit', 'storage', 'mean', 'reported_pm'])
        for prompt_idx, prompt in enumerate(pp_tasks):
            for metric_idx, (name, unit, _) in enumerate(metrics):
                for medium_idx, medium in enumerate(media):
                    mean, error = data[prompt_idx, metric_idx, medium_idx]
                    writer.writerow([prompt, 8, name, unit, medium, f'{mean:.2f}', f'{error:.2f}'])
        for name, unit, _ in metrics:
            for medium in media:
                writer.writerow(['pp262144', 8, name, unit, medium, '', ''])
    print(f'Saved {save_path}')


if __name__ == '__main__':
    output_dir = Path(__file__).resolve().parent
    plot_kvcache(output_dir / 'kvcache_qwen36_q4_0_t8.png')
    save_data(output_dir / 'kvcache_qwen36_q4_0_t8.csv')
