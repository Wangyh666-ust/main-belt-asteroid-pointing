"""Verify the saved CPU pointing models and publish paired, per-asteroid results."""
import gzip
import json
from collections import Counter

import position_correction as experiment
import position_samples as data
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest
from window_report import table

ROOT = data.HERE.parent
SUMMARY = data.HERE / "position_correction_summary.json"
FIGURE = ROOT / "position_correction_cpu.png"
REPORT = ROOT / "position_correction_cpu.html"
METHODS = ("linear","orbit","ml")
GROUPS = {"independent":"独立样本","ml_test":"留出测试组","pilot_ids":"原试点"}
SEED = 655


def verify(saved):
    with gzip.open(experiment.MODELS,"rt",encoding="utf-8") as f:
        bundle = json.load(f)
    if bundle["features"] != data.FEATURES:
        raise ValueError("Feature order changed")
    for name, wanted in saved["sha256"].items():
        if data.digest(data.HERE/name) != wanted:
            raise ValueError(f"Unexpected file version: {name}")
    forecasts = {(r["num"],r["h"]):r for r in saved["predictions"]}
    inputs = {h:[] for h in data.TOLERANCE}
    for line in data.SAMPLES.read_bytes().splitlines():
        rec = json.loads(line)
        if rec["group"] != "ml_train":
            for r in rec["rows"]:
                if "features" in r:
                    inputs[r["h"]].append((rec["num"], r))
    worst = 0.
    checked = 0
    for h, collected in inputs.items():
        spec = bundle["horizons"][str(h)]
        x = np.array([r["features"] for _,r in collected])
        moves = np.column_stack([lgb.Booster(model_str=spec[k]).predict(x,num_threads=4)
                                 for k in ("east","north")])
        for (n,r), move in zip(collected,moves):
            step = move * r["lead"] * spec["scale"]
            u = data.corrected(data.unit(r["orbit"]), step)
            row = forecasts[n,h]
            worst = max(worst,float(data.pilot.sky_error(u,data.unit(row["ml"]))))
            # Independently score RA/Dec with the scalar haversine formula.
            for method in METHODS:
                a,d = np.radians(row[method])
                b,e = np.radians(r["actual"])
                hav = np.sin((d-e)/2)**2 + np.cos(d)*np.cos(e)*np.sin((a-b)/2)**2
                error = 2*np.arcsin(np.sqrt(np.clip(hav,0,1)))*data.pilot.AS
                worst = max(worst,abs(error-row["errors"][method]))
            checked += 1
    if worst>1e-5 or checked!=sum("ml" in r for r in saved["predictions"]):
        raise ValueError(f"Saved-model or independent angle disagreement: {worst}")
    return dict(checked=checked, max_difference_arcsec=worst)


def comparison(a,b):
    delta = a-b
    rng = np.random.default_rng(SEED)
    boots = np.concatenate([np.median(rng.choice(delta,(500,len(delta))),axis=1) for _ in range(20)])
    wins, losses = int(sum(delta>1e-6)),int(sum(delta< -1e-6))
    return dict(wins=wins,losses=losses,ties=len(delta)-wins-losses,median_gain=float(np.median(delta)),
                ci95=np.percentile(boots,[2.5,97.5]).tolist(),
                p=float(binomtest(wins,wins+losses).pvalue) if wins+losses else 1.0)


def summarize(rows):
    all_groups = {}
    for g in GROUPS:
        forecasts = [r for r in rows if r["group"]==g and "ml" in r]
        common = {n for n,k in Counter(r["num"] for r in forecasts).items() if k==4}
        all_groups[g] = {}
        for label, pool in (("available",forecasts),("common_four",[r for r in forecasts if r["num"] in common])):
            cells = {}
            for h in data.TOLERANCE:
                subset = [r for r in pool if r["h"]==h]
                err = {m:np.array([r["errors"][m] for r in subset]) for m in METHODS}
                cells[h] = dict(n=len(subset), lead=float(np.median([r["lead"] for r in subset])),
                                med_p90={m:np.percentile(v,[50,90]).tolist() for m,v in err.items()},
                                ml_over_orbit=comparison(err["orbit"],err["ml"]),
                                ml_over_linear=comparison(err["linear"],err["ml"]),
                                orbit_over_linear=comparison(err["linear"],err["orbit"]))
            all_groups[g][label] = cells
    return all_groups


def figure(summary):
    colors = ("#667589","#284d7c","#ad462c")
    fig, axes = plt.subplots(1,2,figsize=(9.4,4.4),sharey=True,layout="constrained")
    n_common = summary["independent"]["common_four"][7]["n"]
    for ax, key, title in zip(axes,("available","common_four"),
                             ("All available pairs",f"Same {n_common} asteroids at every epoch")):
        cells = summary["independent"][key]
        hs = list(cells)
        for name,label,color,marker in zip(METHODS,("Linear","Two-body","Two-body + ML"),colors,("s","^","o")):
            values = [cells[h]["med_p90"][name][0]/60 for h in hs]
            ax.plot(hs,values,label=label,marker=marker,color=color,linewidth=1.8,markersize=6)
        ax.set(yscale="log",title=title,xlabel="Nominal lead time [days]")
        ax.set_xticks(hs,[f"{h}\n(n={cells[h]['n']})" for h in hs])
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Median pointing error [arcmin]")
    axes[0].legend(frameon=False)
    fig.suptitle("One-night, three-observation forecasts on the independent sample")
    fig.savefig(FIGURE,dpi=170)
    plt.close(fig)


def format_group(cells):
    top, differences = [], []
    for h,c in cells.items():
        values = [" / ".join(f"{n:,.1f}" for n in c["med_p90"][m]) for m in METHODS]
        top.append([h,c["n"],f"{c['lead']:.2f}",*values,c["ml_over_orbit"]["wins"],
                    c["ml_over_linear"]["wins"],c["orbit_over_linear"]["wins"]])
        for key, label in (("ml_over_orbit","ML 对二体"),("ml_over_linear","ML 对线性"),
                           ("orbit_over_linear","二体对线性")):
            d = c[key]
            differences.append([h,label,f"{d['wins']}/{d['losses']}/{d['ties']}",
                                f"{d['median_gain']:,.1f}",f"{d['ci95'][0]:,.1f} 至 {d['ci95'][1]:,.1f}",
                                f"{d['p']:.3g}"])
    return (table(["预报天数","配对天体","实际天数中位","线性 中位 / P90（″）","二体 中位 / P90（″）",
                   "二体+ML 中位 / P90（″）","ML 胜二体","ML 胜线性","二体胜线性"],top)
            +"<details><summary>逐颗改善量与双侧符号检验</summary>"
            +table(["天数","比较","胜/负/平","改善中位（″）","95% 区间（″）","双侧 p"],differences)+"</details>")


def main():
    saved = json.loads(experiment.RESULT.read_bytes())
    audit = verify(saved)
    summary = summarize(saved["predictions"])
    figure(summary)
    SUMMARY.write_text(json.dumps(dict(groups=summary,inventory=saved["inventory"],audit=audit,
                           controls=saved["checks"]),indent=1,allow_nan=False),encoding="utf-8")
    panels = []
    for group, label in GROUPS.items():
        panels.append(f"<h2>{label}</h2>"+format_group(summary[group]["available"])
                      +"<details><summary>仅保留四个时刻均有配对的同一批天体</summary>"
                      +format_group(summary[group]["common_four"])+"</details>")
    status_rows = []
    for g, c in saved["inventory"].items():
        s = c["status"]
        status_rows.append([GROUPS.get(g,"训练组"),c["assigned"],s.get("outside_population",0),
                            s.get("no_eligible_window",0),s.get("high_training_rms",0),
                            s.get("not_converged",0),s["ok"],*[c["with_followup"][str(h)] for h in data.TOLERANCE]])
    a = summary["independent"]["available"]
    c = summary["independent"]["common_four"][30]
    def medians(h):
        return "、".join(f"{a[h]['med_p90'][m][0]/60:.2f}" for m in METHODS)
    headline = (f"在独立样本中，7 天时线性外推、二体定轨、二体加 ML 的中位误差分别为 {medians(7)} 角分，"
                f"30 天时分别为 {medians(30)} 角分。ML 在 7 天和 30 天分别改善了 "
                f"{a[7]['ml_over_orbit']['wins']}/{a[7]['n']} 和 {a[30]['ml_over_orbit']['wins']}/{a[30]['n']} 颗的二体预报。"
                f"四个时刻齐全的 {c['n']} 颗在 30 天时，ML 改善了 {c['ml_over_orbit']['wins']} 颗，"
                f"但两列各自的中位误差为二体 {c['med_p90']['orbit'][0]:,.0f}″、ML {c['med_p90']['ml'][0]:,.0f}″。"
                "逐颗改善和两列中位数的大小关系可以不同。")
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三次单晚观测的小行星位置修正实验</title><style>
body{max-width:1120px;margin:40px auto;padding:0 22px;color:#20303f;font:16px/1.7 system-ui,sans-serif}
h1,h2{line-height:1.28}h2{margin-top:2em}figure{margin:1em 0}img{width:min(100%,900px)}
.scroll{overflow:auto}table{border-collapse:collapse;font-size:14px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:7px 9px;border-bottom:1px solid #d7dfe3;text-align:right}th{background:#e9f0f4}
details{padding:.55em 0}summary{cursor:pointer}a{color:#235477}p{max-width:88ch}</style>
<h1>单晚三次观测能把小行星的未来位置预测多准？</h1>
<p>本地 CPU 位置修正实验。三种方法使用同一小行星、同三次观测、同一未来时刻和测站，各自给出一个赤经、赤纬，以实测方向作球面角距评分。</p>
""" + f"<p>{headline}</p>" + """
<figure><img src="position_correction_cpu.png" alt="独立批可用配对及四个时刻相同天体的三种位置预报中位误差"><figcaption>点表示实测配对的中位误差。纵轴为角分，采用对数刻度。横轴为名义提前量，连线辅助辨读。</figcaption></figure>
<p>表中 P90 为误差的第 90 百分位。逐颗改善以对照误差减所评方法误差计算，正值表示改善。95% 区间按天体有放回抽样一万次估计。各时刻的符号检验为描述性双侧检验，未作多重比较校正。</p>"""
    html += "".join(panels)
    html += "<h2>样本覆盖与失败</h2>"+table(["组别","已分组","近日距未入选","缺合格窗口","拟合残差过大","未收敛",
              "定轨成功","7 天有观测","14 天有观测","21 天有观测","30 天有观测"],status_rows)
    html += """<p>沿用 v5c 冻结天体。每颗取原试点规则下最早合格的截止时间，同站 CCD 的 3 次观测跨 10 分钟至 4 小时。窗口选择要求有原试点所用的周、双周历史和 7、30 天后续观测。仅将单晚三条坐标给预测器。样本来自有充足历史记录的主带候选天体，近日距至少 1.3 AU。每个时刻从截止时间算起取最近一条合格实测，7、14、21 天允许 ±2 天，30 天允许 ±5 天。原 7、30 天保留既有历元和测站。配对须三种方法都有预报。</p>
<h2>学习方法与复现</h2>
<p>经典对照复用试点的恒角速度外推及带主带软约束的二体定轨。将实测方向投到以二体预报方向为原点的赤道坐标切平面，用球面对数映射得到东西、南北有符号角偏移，除以实际提前天数制作两个回归标签。推理时乘回提前天数，以球面指数映射得到修正后的方向。</p>
<p>27 个输入只用短弧、二体和线性预报、已知预报历元及测站几何。包括观测跨度、角速度分量、三次观测的线性偏离、弧内拟合残差、太阳和测站相对方向、测站速度、两种经典预报的有符号差异。天体编号只用于分组。各时刻独立训练两个梯度提升树回归器（LightGBM，L1），分别预测东西、南北修正。在冻结训练组内按天体作四折验证，按验证集球面角误差中位数选择叶数（7 或 15）、提升轮数（80 或 200）与修正系数（0、0.5 或 1），然后用该时刻的全部训练天体重拟合。</p>
<p>独立 96 颗的经典对照结果曾在 v5c 报告中公开；这些天体和另一个留出测试组均未参与位置修正训练或选参。单个方向的赤经、赤纬可由保存的模型及输入逐颗重放。本轮衡量指向误差，未测望远镜的实际找回率。</p>"""
    counts = "、".join(str(saved["selection"][str(h)]["n_train"]) for h in data.TOLERANCE)
    html += (f"<p>7、14、21、30 天实际训练天体数分别为 {counts}。</p>"
             f"<p>原先 48＋96 颗的 288 个已记录时刻已核对输入、历元、测站、经典预报和实测方向。"
             f"经典预报与旧结果的最大差异为 {saved['checks']['max_baseline_difference_arcsec']:.2g}″。"
             f"重新加载保存的模型，并用独立的半正矢公式核验 {audit['checked']} 个三方预报，最大差异为 {audit['max_difference_arcsec']:.2g}″。</p>")
    html += """<p>在 cloud 目录依次运行 <code>python position_samples.py --workers 10</code>、<code>python position_correction.py</code>、<code>python position_report.py</code> 可复现本实验。</p>
<p><a href="cloud/position_correction_summary.json">配对统计与核验</a> · <a href="cloud/position_correction_cpu.json">逐颗位置、误差和训练配置</a> · <a href="cloud/position_samples_cpu.jsonl">逐颗训练观测与特征</a> · <a href="cloud/position_correction_models.json.gz">训练好的模型</a> · <a href="short_arc_report_v5c.html">上一轮实验</a></p></html>"""
    REPORT.write_text(html,encoding="utf-8")
    print("Verified saved predictions",audit,flush=True)
    print(REPORT,flush=True)


if __name__ == "__main__":
    main()
