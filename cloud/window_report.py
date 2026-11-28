"""Generate the paired point-prediction figure and the Chinese research report."""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIGS = {'tracklet_3': '单晚 3 条', 'week_8': '周内 8 条', 'fortnight_8': '两周内 8 条'}
COHORTS = {'pilot': '原试点', 'independent': '独立批'}
LINEAR = 'constant_angular_velocity'
ORBIT = 'two_body'


def read(name):
    return json.loads((HERE / name).read_bytes())


def paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    wins, losses = int(np.sum(b < a)), int(np.sum(b > a))
    ties = len(a) - wins - losses
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.
    return wins, losses, ties, p


def numbers(values):
    a = np.asarray(values)
    return f'{np.median(a):,.1f} / {np.percentile(a, 90):,.1f}'


def table(head, rows):
    def cell(v, tag):
        return f'<{tag}>{html.escape(str(v))}</{tag}>'
    headers = ''.join(cell(h, 'th') for h in head)
    body = ''.join('<tr>' + ''.join(cell(v, 'td') for v in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></div>'


def point_tables(rows):
    points, priors = [], []
    for cohort, group in COHORTS.items():
        for cfg, label in CONFIGS.items():
            for h in (7, 30):
                subset = [r for r in rows if (r['cohort'], r['config'], r['horizon_days']) == (cohort, cfg, h)]
                good = [r for r in subset if ORBIT in r['forecasts']]
                a, b = [[r['forecasts'][m]['error_arcsec'] for r in good] for m in (LINEAR, ORBIT)]
                win, loss, ties, p = paired(a, b)
                diffs = np.array(a) - b
                boot = np.random.default_rng(917).choice(diffs, (10000, len(diffs)), replace=True)
                lo, hi = np.percentile(np.median(boot, axis=1), [2.5, 97.5])
                span = np.median([r['train_span_days'] for r in good])
                span_text = f'{1440*span:.1f} 分钟' if cfg == 'tracklet_3' else f'{span:.2f} 天'
                points.append([group, label, h, f'{len(good)}/{len(subset)}',
                               f'{np.median([r["lead_days"] for r in good]):.2f}',
                               numbers(a), numbers(b), f'{win}/{loss}/{ties}',
                               f'{np.median(diffs):,.1f} [{lo:,.1f}, {hi:,.1f}]', span_text])
                valid = [r for r in subset if 'ar_mainbelt' in r['forecasts'] and 'ar_unfiltered' in r['forecasts']]
                for membership in ('point', 'family'):
                    if membership == 'point':
                        f = [[r['forecasts'][m]['error_arcsec'] for r in valid]
                             for m in ('ar_unfiltered', 'ar_mainbelt')]
                    else:
                        f = [[r['family_error_medians_arcsec'][m] for r in valid]
                             for m in ('ar_unfiltered','ar_mainbelt')]
                    win, loss, ties, p = paired(*f)
                    priors.append([group, label, h, '代表轨道' if membership == 'point' else '族误差中位数',
                                   f'{len(valid)}/{len(subset)}', f'{np.median(f[0]):,.1f}',
                                   f'{np.median(f[1]):,.1f}', f'{win}/{loss}/{ties}',
                                   f'{np.median(np.asarray(f[1])/f[0]):.3f}', f'{p:.3g}'])
    return points, priors


def point_figure(rows):
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.4), sharex=True, sharey=True,
                             layout='constrained')
    colors = {'pilot': '#25546d', 'independent': '#b55235'}
    for i, (cohort, title) in enumerate((('pilot', 'Original 48'), ('independent', 'Independent 96'))):
        for j, h in enumerate((7, 30)):
            ax = axes[i, j]
            use = [r for r in rows if r['cohort'] == cohort and r['config'] == 'tracklet_3'
                   and r['horizon_days'] == h and ORBIT in r['forecasts']]
            x, y = [np.array([r['forecasts'][m]['error_arcsec'] for r in use]) for m in (LINEAR, ORBIT)]
            ax.scatter(x, y, s=23, color=colors[cohort], alpha=.7, linewidths=0)
            ax.axline((1, 1), (10, 10), color='#333333', linestyle='--', linewidth=1)
            ax.set(xscale='log', yscale='log', title=f'{title}  |  ~{h} days')
            ax.text(.04,.94,f'Two-body closer for {sum(y<x)}/{len(x)}',transform=ax.transAxes,
                    va='top', fontsize=10, bbox=dict(facecolor='white',edgecolor='none',alpha=.87))
            ax.grid(which='major', alpha=.21)
    all_errors = [r['forecasts'][m]['error_arcsec'] for r in rows if r['config']=='tracklet_3'
                  for m in (LINEAR, ORBIT) if m in r['forecasts']]
    limits = (min(all_errors)/1.3, max(all_errors)*1.3)
    for ax in axes.flat:
        ax.set(xlim=limits, ylim=limits, aspect='equal')
    fig.supxlabel('Constant angular velocity  |  angular error (arcsec)')
    fig.supylabel('Two-body fit with main-belt prior  |  angular error (arcsec)')
    fig.suptitle('Forecasting from three observations in one night', fontsize=16)
    fig.savefig(ROOT/'point_forecasts_v5c.png', dpi=190)
    plt.close(fig)


def point_sections(points, priors):
    independent = [r for r in points if r[0]=='独立批' and r[1]=='单晚 3 条']
    short_prior = {r[3]: r for r in priors if r[:3] == ['独立批','单晚 3 条',7]}
    comparison='。'.join(f'约 {r[2]} 天后，线性外推和二体定轨的中位误差分别为 '
                        f'{r[5].split(" / ")[0]}″、{r[6].split(" / ")[0]}″，二体定轨胜/负/平为 {r[7]}'
                        for r in independent)
    style='body{font:16px/1.65 system-ui,sans-serif;color:#202f39;max-width:1100px;margin:35px auto;padding:0 24px} h1,h2,h3{line-height:1.35} h2{margin-top:2em} a{color:#195873} table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px} th,td{border-bottom:1px solid #d9e0e5;padding:6px 9px;text-align:right} th{background:#eaf1f3} th:first-child,td:first-child{text-align:left} .scroll{overflow-x:auto} img{width:min(100%,850px)} summary{cursor:pointer;font-weight:bold} figure{margin:18px 0} figcaption{font-size:14px} section{break-inside:avoid}'
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>短弧观测预测小行星位置 · 修订实验报告</title><style>{style}</style>
<h1>短弧观测预测小行星的未来位置</h1>
<p>修订实验报告 · 2026 年 11 月 28 日</p>
<p>给定同一颗主带小行星的几次观测，同一时刻的二体定轨和恒角速度外推，哪种方法更接近后续实测的天空位置？在 96 颗独立天体的单晚 3 条观测上，{comparison}。</p>
<h2>同一位置预报的逐颗比较</h2>
<figure><img src="point_forecasts_v5c.png" alt="单晚三次观测的原试点与独立样本的逐颗位置误差散点图"><figcaption>每点一颗天体。对角线下方表示二体定轨更准，两个坐标轴都是对数尺度。</figcaption></figure>
<p>比较统一使用截止时刻后的同一条真实观测、相同站点和球面角距。7 天的允许偏差为 ±2 天，30 天为 ±5 天。两种方法均有结果时才计算配对精度。分母保留所有符合入选条件的目标。</p>
{table(['样本','训练弧','目标提前量/天','配对/入选','实际提前量中位/天','线性中位 / P90（″）','二体中位 / P90（″）','二体胜/负/平','逐颗改善中位 [95% 区间]（″）','配对实际弧长中位'],points)}
<p>改善为每颗的线性误差减二体误差；区间按天体有放回抽样 10,000 次估计。单点列使用 pilot 的带主带软约束的二体解。预报赤经、赤纬、实际历元、站点、训练观测和失败状态均可在逐颗文件中追溯。</p>
<h2>筛选候选轨道如何影响望远镜指向</h2>
<p>在独立批的单晚 3 条、约 7 天预报上，以候选族误差中位数衡量，主带筛选的胜/负/平为 {short_prior['族误差中位数'][7]}。以预先选定的代表轨道指向天空，胜/负/平为 {short_prior['代表轨道'][7]}。候选族的改善没有同等幅度地反映在实际指向上。</p>
<p>每个配对共享同一个短弧轨道族。主带筛选保留半长轴 1.8–3.6 AU 的成员；未加此筛选的轨道族仍施加束缚轨道等物理限制。代表成员在评估前选定，规则为半长轴和偏心率到各自族中位数的相对距离平方和最小。该成员产生一个天空位置。“族误差中位数”描述各候选成员相对观测的典型偏差。网格点未作后验概率加权。</p>
{table(['样本','训练弧','天','统计量','配对/入选','未筛选（″）','主带筛选（″）','筛选胜/负/平','逐颗比值中位','双侧 p'],[r for r in priors if r[1]=='单晚 3 条'])}
<details><summary>展开其余观测弧</summary>{table(['样本','训练弧','天','统计量','配对/入选','未筛选（″）','主带筛选（″）','筛选胜/负/平','逐颗比值中位','双侧 p'],[r for r in priors if r[1]!='单晚 3 条'])}</details>
<p>符号检验排除平局，报告未经多重比较校正的双侧精确 p 值。两列总体中位数之比可能与逐颗比值中位数不同。</p>
'''


def report(point, points, priors):
    ml, core, split = (read(n) for n in ('ml_window_v5c.json','core_table_v5c.json','frozen_targets_v5c.json'))
    ml_names = {'mean_baseline':'均值', 'power_law':'弧长与条数的幂律', 'AR_spread_only(lgb)':'仅轨道族摘要',
                'AR_spread+attr(lgb)':'轨道族与可归属量','all_feats_lightgbm':'LightGBM 全特征',
                'all_feats_histgb':'HistGB 全特征','all_feats_rf':'随机森林全特征',
                'all_feats_mlp':'MLP 全特征','ablation_no_AR':'LightGBM 移除轨道族摘要',
                'ablation_no_ext_features':'LightGBM 移除观测序列特征','h30_lightgbm':'LightGBM 全特征，30 天内'}
    mltable = table(['模型', '测试 R²', '平均绝对误差（dex）'],
                    [[ml_names[k],f'{r["r2"]:.3f}',f'{r["mae"]:.3f}'] for k,r in ml['results'].items()])
    coretable = table(['窗口上限/天','条数','主带筛选','尝试数','空族数','7 天内可评分数','7 天内中位 / P90（″）',
                       '30 天内可评分数','30 天内中位 / P90（″）'],
                      [[r['W'],r['n'],'开' if r['prior'] else '关',r['n_cells'],r['empty'],r['n_score7'],
                        f'{r["m7"]:,.1f} / {r["p7"]:,.1f}',r['n_score30'],f'{r["m30"]:,.1f} / {r["p30"]:,.1f}']
                       for r in core.values()])
    audit = ml['paired_feature_repair']
    quality = read('quality_v5c.json')
    validation = read('validation_v5c.json')
    day = validation['paired_timing']['1_3']['7']
    q7 = quality['horizons']['7']
    prior_day = quality['paired_prior']['1_3_7']
    if prior_day['n'] != day['paired_targets'] or q7['scored'] != ml['n_rows']:
        raise ValueError('G3, validation and ML disagree on evaluation denominators')
    long_arc = core['90_15_None']
    long_check = ''
    if 'family_fit_median_below_3' in long_arc:
        long_check = (f'在 90 天窗口、最多 15 条且未加主带筛选时，{long_arc["n_cells"]} 个尝试中'
                      f'有 {long_arc["n_cells"]-long_arc["empty"]} 个保留了候选族，'
                      f'其中 {long_arc["family_fit_median_below_3"]} 个的族内拟合 RMS 中位数小于 3″。')
    content=point_sections(points, priors)+f'''<h2>3000 颗天体的窗口实验</h2>
<p>每颗按观测密度和后续可用性选窗，再取分散的训练点。表中“条数”为配置的取点上限。各天体、各配置先计算每个候选轨道在窗口结束至预测期限内多次后续观测上的角距 RMS，再取族中位数。P90 是这些天体级误差的第 90 百分位。实际弧长达到 20 天时使用最小二乘协方差分支，必要时退回系统性测距。空族指当前流程没有保留下候选轨道。</p>
<p>正式结果包含 {quality['unique_targets']:,} 个唯一天体、{quality['program_errors']} 个目标级程序错误、{quality['attempted_cells']:,} 个已尝试配置（含两种主带筛选）。另有 {quality['skipped_windows']} 个窗口上限未找到合格窗口。7 天内有 {q7['scored']:,} 个配置可评分，{q7['no_followup']:,} 个缺少足够后续观测，{q7['followup_but_no_family']:,} 个虽有后续观测但没有保留下候选轨道。</p>
<p>协方差分支允许弧内拟合门槛随名义解残差放宽，采用 3″ 与“名义残差 × 1.5 + 0.5″”中的较大值。{long_check}位置预报精度另由未来数据检验。</p>
<p>以 24 小时窗口、最多 3 次输入为例，两种筛选条件均可评分的 {day['paired_targets']:,} 颗天体中，实际观测跨度中位数为 {24*day['span_days']:.1f} 小时。在“7 天内”评分时，先逐颗取后续观测相对最后一次输入的提前量中位数，再跨天体取中位数，得到 {day['followup_lead_days_from_last_input']:.2f} 天。上面的单点实验则明确寻找约第 7 天的观测。</p>
<p>在这批相同目标上，主带筛选后与筛选前的族误差之比逐颗取中位数为 {prior_day['median_ratio']:.3f}，胜/负/平为 {prior_day['wins']}/{prior_day['losses']}/{prior_day['ties']}。<a href="cloud/quality_v5c.json">各配置的配对比值及评分分母</a></p>
<details open><summary>各配置的误差和失败数</summary>{coretable}</details>
<p><a href="cloud/fig_window_scaling.png">族误差随输入窗口变化</a> · <a href="cloud/fig_horizon.png">族误差随评估区间变化</a> · <a href="cloud/fig_failrate.png">各配置的空族率</a></p>
<h2>附属实验：预测轨道族未来会偏多远</h2>
<p>ML 的目标为上述族误差（单位为角秒）的十进制对数，取对数前下限为 0.05″。共得到 {ml['n_rows']:,} 个 7 天内可评分的配置行。30 天模型沿用这批行，再按 30 天标签可用性取交集。正式训练使用 {ml['used']['train_targets']} 颗、{ml['used']['train_rows']:,} 行，测试使用 {ml['used']['test_targets']} 颗、{ml['used']['test_rows']:,} 行。相同天体的所有配置都在同一侧。全特征消融的两侧都提供已知的主带筛选开关。MLP 对特征作反双曲正弦变换，并只用训练集拟合标准化。每行权重相同，因此有较多可评分配置的天体权重较大。</p>
{mltable}
<p><a href="cloud/fig_three_way.png">各模型在冻结测试组上的误差预测成绩</a></p>
<p>在实际弧长小于 20 天、两种取点方式都可计算特征的相同行上，使用相同标签、相同训练与测试天体，旧取点的 LightGBM 测试 R² 为 {audit['legacy']['r2']:.3f}，精确索引取点为 {audit['aligned']['r2']:.3f}。测试共 {audit['aligned']['n_test']:,} 行，旧方式在 {audit['test_mismatched_rows']:,} 行改变了输入观测，其中 {audit['test_after_cutoff_rows']:,} 行包含截止时刻后的观测。旧方式仅作回溯诊断。</p>
{table(['训练天体数','固定测试集 R² 均值','三种种子的标准差'],[[n,f'{d["mean"]:.3f}',f'{d["std"]:.3f}'] for n,d in ml['learning_curve'].items()])}
<h2>复现、适用范围和数据</h2>
<p>原 48 颗与独立 96 颗均来自已知主带候选体，近日距至少 1.3 AU，且需有符合时刻要求的后续观测。独立批在评分前以固定种子从原试点和 G3 之外筛选，检查了 {split['independent_candidates_inspected']} 个候选。原试点与 G3 重叠的 {len(split['pilot_and_g3'])} 颗从 ML 划分中剔除。正式重放的 pilot 单点误差与原逐颗记录的最大差值为 {point['pilot_max_difference_arcsec']:.3g}″。时间跨度、选点方式、动力学近似和密集历史观测的入选条件限制结论的推广；本轮没有训练输出天球位置的 Transformer，也没有校准天空搜索区域的覆盖率。</p>
<p>按原始观测缓存逐颗重放取点，共核对 {validation['checked_cells']:,} 个配置的观测索引、训练跨度和后续评分条数。在预定的 {validation['independent_angle_check_targets']} 颗天体上，使用向量叉积与点积的 atan2 公式独立核对 {validation['independent_angle_checks']:,} 个线性 RMS，最大差异 {validation['max_angle_difference_arcsec']:.3g}″。</p>
<p>观测来自本地缓存的 Minor Planet Center 天测记录。固定名单和原始数据保留后，可在 <code>cloud</code> 目录用 <code>python point_benchmark.py run</code> 重放单点预报，用 <code>python run_window.py</code> 续算 G3、重建汇总、ML 和本报告。审计文件记录了原始输出、分组和主要源文件的 SHA-256，便于核对版本。</p>
<p><a href="cloud/frozen_targets_v5c.json">冻结的天体编号与独立观测</a> · <a href="cloud/point_results_v5c.json">逐颗单点与轨道族结果</a> · <a href="cloud/window_results_v5c.jsonl">G3 原始记录</a> · <a href="cloud/core_table_v5c.json">配置汇总</a> · <a href="cloud/ml_window_v5c.json">ML 结果</a> · <a href="cloud/validation_v5c.json">全量核对与文件 SHA-256</a></p></html>'''
    target = ROOT / 'short_arc_report_v5c.html'
    pending = target.with_suffix('.tmp')
    pending.write_text(content, encoding='utf-8')
    pending.replace(target)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--points-only',action='store_true')
    args=parser.parse_args()
    point=read('point_results_v5c.json')
    point_figure(point['predictions'])
    pts, prs=point_tables(point['predictions'])
    if args.points_only:
        destination = ROOT/'short_arc_report_v5c.html'
        if not destination.exists() or 'data-stage="points"' in destination.read_text(encoding='utf-8'):
            note = ('<p data-stage="points"><strong>位置预报验证已完成。</strong> '
                    '3000 颗窗口实验与附属 ML 结果待全量核验后更新。'
                    '<a href="cloud/point_results_v5c.json">逐颗位置预报</a> · '
                    '<a href="cloud/frozen_targets_v5c.json">冻结名单</a></p>')
            destination.write_text(point_sections(pts, prs).replace('<h2>', note+'<h2>', 1)
                                   + '</html>', encoding='utf-8')
    else:
        report(point, pts, prs)
    for row in pts:
        print(row)
