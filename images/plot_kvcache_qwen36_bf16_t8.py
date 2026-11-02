"""Plot the section 2.3, 8-thread KV-cache results in the reference bar-chart style."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np


# Source: benchmark_script/v10：Agent长程任务-CPU长上下文推理.pdf, section 2.3, pp. 8-9.
# Each metric has recompute, DRAM, SSD columns, in that order.
# Metrics: TTFT (ms), Prefill eval (tokens/s), Effective prompt (tokens/s).
# Preserve the source's prompt labels and reported ± values; pp262144 is missing.
TABLE = """
pp128    77.59±0.18      30.94±7.11    262.98±0.71      1672.95±2.43  76.42±0.10 75.23±1.87 1670.72±2.43  4446.58±1213.74    488.45±1.64
pp256    183.87±0.70     31.67±7.53    270.90±1.93      1402.83±2.81  76.28±1.73 75.48±1.64 1402.00±2.80  8711.48±2472.08    948.04±6.79
pp512    266.98±0.26     37.64±0.49    289.19±0.92      1925.31±1.65  76.83±0.50 76.04±1.38 1924.33±1.68  14057.67±78.10     1775.67±5.57
pp1024   520.53±0.61     36.19±9.02    328.94±1.22      1971.84±3.45  75.94±0.17 75.72±0.19 1971.09±3.49  30640.83±9049.32   3121.33±11.72
pp2048   1027.96±5.11    47.05±0.21    408.17±11.58     1994.91±10.06 75.82±0.21 74.52±1.80 1994.37±10.05 44338.12±204.68    5035.75±138.44
pp4096   2058.15±9.97    50.06±15.36   553.76±2.34      1991.64±9.66  75.95±0.11 74.87±2.11 1991.26±9.65  90872.12±33978.29  7408.52±31.27
pp8192   4193.08±24.47   91.45±0.38    857.24±6.04      1954.77±11.37 73.56±0.15 73.45±0.10 1954.43±11.37 90467.03±355.57    9568.62±68.00
pp16384  8422.56±30.30   123.91±16.03  1571.97±186.49   1945.84±6.90  73.08±0.18 72.52±0.96 1945.52±6.91  135262.68±19296.93 10522.63±1170.96
pp32768  17215.20±78.72  229.52±0.73   2636.53±14.25    1903.94±8.69  72.13±0.09 70.98±1.86 1903.63±8.68  143530.61±291.76   12434.36±67.56
pp65535  35944.84±170.97 424.04±5.76   5220.42±443.73   1823.64±8.63  69.65±0.25 68.58±1.58 1823.31±8.65  154993.18±2089.12  12614.23±1022.25
pp131077 78544.19±75.20  816.55±9.58   10385.48±449.48  1669.18±1.64  66.58±0.18 63.76±0.13 1668.86±1.60  160715.93±1888.36 12638.26±553.29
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
    ('Prefill eval', 'tokens/s', 'higher is better'),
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
    fig.suptitle('Qwen3.6-35B-A3B BF16.gguf - KV Cache Performance (Thread=8)',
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
             'TTFT speedup = recompute / cache   |   Throughput ratio = cache / recompute   |   >1x is better than recompute',
             ha='center', fontsize=10, color='#333333')
    fig.text(0.5, 0.027,
             'Bars: reported means; error bars: reported ± values. Linear y-axes start at zero and scale independently by panel.',
             ha='center', fontsize=9, color='#333333')
    fig.text(0.5, 0.010,
             'Source: benchmark PDF, section 2.3, pp. 8-9 (8 threads). pp262144: no data, omitted. pp65535 / pp131077: source labels preserved.',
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
    plot_kvcache(output_dir / 'kvcache_qwen36_bf16_t8.png')
    save_data(output_dir / 'kvcache_qwen36_bf16_t8.csv')
