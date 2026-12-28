# -*- coding: utf-8 -*-
"""阶段五扩展评估：检索增强的选择性分诊（近邻一致性门控 + 回升）。

协议（与阶段四一致，不碰 test 调参）：
  1. 固定阶段四工件与 TF-IDF；用 **train** 构造余弦近邻索引；
  2. 在 dev 上网格选择 (k, gamma, rho)：目标为最小化期望代价，
     约束为 dev 误派率不高于基线、自动派单精确率不低于基线；
  3. 冻结参数后，在 test 上只评估一次：基线 / 仅门控 / 仅回升 / 门控+回升，
     以及近邻投票单独作为分类器的性能；
  4. 输出配对自助法区间、子组、鲁棒性、案例与延迟，写入 results/stage5_eval.json。

用法：
    python scripts/run_stage5_eval.py            # 全量（dev 选参 + test 只评估一次）
    python scripts/run_stage5_eval.py --dev-only # 只做 dev 选参，不读 test
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from cfpb_triage import config, metrics
from cfpb_triage.data_access import load_sample, split_records
from cfpb_triage.retrieval import (DEFAULT_K, RetrievalIndex, apply_policy,
                                   neighbor_evidence)
from cfpb_triage.service import InputError, TriageService, decide
from run_system_eval import perturb

COST = {"miss": 10.0, "review": 1.0, "review_anchor_penalty": 0.8,
        "escalate": 1.3, "note": "与阶段四 freeze_model.py 相同的显式代价模型"}
TAU_AUTO, TAU_REVIEW = 0.50, 0.20
K_GRID = (5, 10, 15, 20)
GAMMA_GRID = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)
RHO_GRID = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
SEED = config.SEED


# ------------------------------------------------------------------ 基础评估
def pct(x: float, nd: int = 2) -> float:
    return round(float(x) * 100, nd)


def per_case_cost(status, pred_idx, y_idx):
    """返回逐条代价数组（用于配对自助法）。"""
    n = len(status)
    cost = np.zeros(n, dtype=np.float64)
    for i in range(n):
        st = status[i]
        if st == "auto":
            if pred_idx[i] != y_idx[i]:
                cost[i] += COST["miss"]
        elif st == "review":
            cost[i] += COST["review"]
            if pred_idx[i] != y_idx[i]:
                cost[i] += COST["review_anchor_penalty"]
        elif st == "rejected":
            cost[i] += COST["review"]
        else:
            cost[i] += COST["escalate"]
    return cost


def summarize(status, pred_idx, y_idx, y_labels, labels, n_total):
    n = len(status)
    auto = int(sum(1 for s in status if s == "auto"))
    review = int(sum(1 for s in status if s == "review"))
    escalate = int(sum(1 for s in status if s == "escalate"))
    rejected = int(sum(1 for s in status if s == "rejected"))
    auto_ok = sum(1 for s, p, y in zip(status, pred_idx, y_idx) if s == "auto" and p == y)
    mis = sum(1 for s, p, y in zip(status, pred_idx, y_idx) if s == "auto" and p != y)
    rev_hit = sum(1 for s, p, y in zip(status, pred_idx, y_idx) if s == "review" and p == y)
    per = per_case_cost(status, pred_idx, y_idx)
    ans_true = [y for s, y in zip(status, y_labels) if s == "auto"]
    ans_pred = [labels[p] for s, p in zip(status, pred_idx) if s == "auto"]
    auto_f1 = metrics.macro_f1(ans_true, ans_pred, labels=labels) if ans_true else 0.0
    return {
        "n": n_total,
        "n_valid": n,
        "cost_per_1000": round(float(per.mean() * 1000), 1),
        "auto_share": pct(auto / n_total, 2),
        "review_share": pct(review / n_total, 2),
        "escalate_share": pct(escalate / n_total, 2),
        "rejected_share": pct(rejected / n_total, 2),
        "auto_precision": pct(auto_ok / auto, 2) if auto else 0.0,
        "misroute_rate": pct(mis / n_total, 2),
        "misroute_rate_valid": pct(mis / n, 2),
        "e2e_success_rate": pct(1 - mis / n_total, 2),
        "first_pass_rate": pct(1 - (mis + rejected) / n_total, 2),
        "review_suggestion_hit": pct(rev_hit / review, 2) if review else 0.0,
        "auto_subset_macro_f1": round(float(auto_f1), 4),
        "counts": {"auto": auto, "review": review, "escalate": escalate,
                   "rejected": rejected, "auto_correct": auto_ok, "misroute": mis},
    }


def load_artifact():
    art = pickle.loads(config.ARTIFACT.read_bytes())
    fb = art["feature_bank"]
    model = art["classifier"]
    labels = list(model.labels)
    return fb, model, labels


def baseline_decisions(service: TriageService, rows, with_validation: bool):
    """逐条复现阶段四链路：校验 -> TF-IDF -> softmax(2z) -> 三段式路由。"""
    labels = service.labels
    lab2i = {l: i for i, l in enumerate(labels)}
    status, pred = [], []
    proba, chars, texts = [], [], []
    row_keep = []   # 保留原始下标（有效行）
    for i, c in enumerate(rows):
        if with_validation:
            try:
                text = service.validate({"narrative": c.narrative})
            except InputError:
                status.append("rejected"); pred.append(-1)
                proba.append([0.0] * len(labels)); chars.append(0); texts.append("")
                continue
        else:
            text = c.narrative.strip()
        row_keep.append(i)
        texts.append(text)
        chars.append(len(text))
        proba.append([])
        status.append("_")
        pred.append(-1)
    # 只有有效行进入模型
    X = service.feature_bank.transform([texts[i] for i in row_keep])
    P = service.model.predict_proba(X)
    for j, i in enumerate(row_keep):
        d = decide(P[j], chars[i], labels, TAU_AUTO, TAU_REVIEW)
        status[i] = d.status
        if d.status == "escalate":
            pred[i] = -1
        else:
            pred[i] = lab2i[d.label]
        proba[i] = P[j].tolist()
    return {
        "status": status, "pred": np.asarray(pred, dtype=np.int32),
        "chars": np.asarray(chars, dtype=np.int32),
        "proba": np.asarray(proba, dtype=np.float64),
        "texts": texts, "valid_rows": row_keep, "X": X,
    }


# ------------------------------------------------------------------ dev 选参
def dev_grid(base, index, labels, y_dev):
    n = len(base["status"])
    K = len(labels)
    idx_all = base["idx20"]
    sims_all = base["sims20"]
    y_train = index.y_train
    base_cost = per_case_cost(base["status"], base["pred"], y_dev)
    base_cost_per_1000 = float(base_cost.mean() * 1000)
    base_mis = float(np.mean([1 for s, p, y in zip(base["status"], base["pred"], y_dev)
                              if s == "auto" and p != y]))
    base_auto = sum(1 for s in base["status"] if s == "auto")
    base_ok = sum(1 for s, p, y in zip(base["status"], base["pred"], y_dev)
                  if s == "auto" and p == y)
    base_prec = base_ok / base_auto if base_auto else 0.0
    base_stat = summarize(base["status"], base["pred"], y_dev,
                          [labels[v] for v in y_dev], labels, n)

    rows = []
    ev_cache = {}
    for k in K_GRID:
        ev = neighbor_evidence(idx_all, sims_all, y_train, K, base["pred"], k=k)
        ev_cache[k] = ev
        for gamma in GAMMA_GRID:
            for rho in RHO_GRID:
                st, act = apply_policy(base["status"], base["pred"], base["chars"],
                                       ev, labels, gamma=gamma, rho=rho)
                s = summarize(st, base["pred"], y_dev, [labels[v] for v in y_dev],
                              labels, n)
                feas = (s["misroute_rate"] <= base_stat["misroute_rate"] + 1e-9
                        and s["auto_precision"] >= base_stat["auto_precision"] - 1e-9)
                if not feas:
                    continue
                rows.append({"k": k, "gamma": gamma, "rho": rho,
                             "cost_per_1000": s["cost_per_1000"],
                             "auto_share": s["auto_share"],
                             "misroute_rate": s["misroute_rate"],
                             "auto_precision": s["auto_precision"],
                             "review_suggestion_hit": s["review_suggestion_hit"],
                             "demote": int((act == "demote").sum()),
                             "promote": int((act == "promote").sum())})
    rows.sort(key=lambda r: (r["cost_per_1000"], -r["auto_share"], r["k"], r["rho"], r["gamma"]))
    return {
        "baseline": base_stat,
        "constraint": {"misroute_rate_le": base_stat["misroute_rate"],
                       "auto_precision_ge": base_stat["auto_precision"]},
        "n_feasible": len(rows),
        "top": rows[:12],
        "best": rows[0] if rows else {"k": DEFAULT_K, "gamma": 0.70, "rho": 0.85},
        "ev_cache": ev_cache,
    }


# ------------------------------------------------------------------ 自助法区间
def paired_bootstrap(base_status, base_pred, ext_status, ext_pred, y_idx,
                     n_boot: int = 1000, seed: int = SEED):
    rng = np.random.default_rng(seed)
    n = len(y_idx)
    base_cost = per_case_cost(base_status, base_pred, y_idx)
    ext_cost = per_case_cost(ext_status, ext_pred, y_idx)
    base_auto = np.array([1.0 if s == "auto" else 0.0 for s in base_status])
    ext_auto = np.array([1.0 if s == "auto" else 0.0 for s in ext_status])
    base_mis = np.array([1.0 if (s == "auto" and p != y) else 0.0
                         for s, p, y in zip(base_status, base_pred, y_idx)])
    ext_mis = np.array([1.0 if (s == "auto" and p != y) else 0.0
                        for s, p, y in zip(ext_status, ext_pred, y_idx)])
    d_cost = ext_cost - base_cost
    d_auto = ext_auto - base_auto
    d_mis = ext_mis - base_mis
    cost_b, auto_b, mis_b = [], [], []
    for _ in range(n_boot):
        j = rng.integers(0, n, n)
        cost_b.append(d_cost[j].mean() * 1000)
        auto_b.append(d_auto[j].mean() * 100)
        mis_b.append(d_mis[j].mean() * 100)
    def ci(arr, point):
        return {"point": round(float(point), 2),
                "ci95": [round(float(np.percentile(arr, 2.5)), 2),
                         round(float(np.percentile(arr, 97.5)), 2)],
                "bootstrap_mean": round(float(np.mean(arr)), 2)}
    return {
        "cost_delta_per_1000_ext_minus_base": ci(cost_b, d_cost.mean() * 1000),
        "auto_share_delta_pp": ci(auto_b, d_auto.mean() * 100),
        "misroute_rate_delta_pp": ci(mis_b, d_mis.mean() * 100),
    }


# ------------------------------------------------------------------ 子组与案例
LENGTH_BUCKETS = (("<200", 0, 200), ("200-599", 200, 600),
                  ("600-1499", 600, 1500), (">=1500", 1500, 10**9))


def subgroup_stats(rows, base, ext_status, ext_pred, y_idx, labels):
    n = len(rows)
    base_per = per_case_cost(base["status"], base["pred"], y_idx)
    ext_per = per_case_cost(ext_status, ext_pred, y_idx)
    years = np.array([c.date[:4] for c in rows])
    lengths = np.array([len(c.narrative) for c in rows])
    ylabels = [c.product for c in rows]

    def agg(mask):
        m = np.where(mask)[0]
        if len(m) == 0:
            return None
        b_auto = sum(1 for i in m if base["status"][i] == "auto")
        e_auto = sum(1 for i in m if ext_status[i] == "auto")
        b_mis = sum(1 for i in m if base["status"][i] == "auto" and base["pred"][i] != y_idx[i])
        e_mis = sum(1 for i in m if ext_status[i] == "auto" and ext_pred[i] != y_idx[i])
        return {"n": int(len(m)),
                "base_cost": round(float(base_per[m].mean() * 1000), 1),
                "ext_cost": round(float(ext_per[m].mean() * 1000), 1),
                "base_auto": pct(b_auto / len(m), 1),
                "ext_auto": pct(e_auto / len(m), 1),
                "base_mis": pct(b_mis / len(m), 2),
                "ext_mis": pct(e_mis / len(m), 2)}

    out = {"year": {}, "length": {}, "product": {}}
    for yr in sorted(set(years.tolist())):
        out["year"][yr] = agg(years == yr)
    for name, lo, hi in LENGTH_BUCKETS:
        out["length"][name] = agg((lengths >= lo) & (lengths < hi))
    for lb in labels:
        mask = np.array([x == lb for x in ylabels])
        if mask.any():
            out["product"][lb] = agg(mask)
    return out


def pick_cases(rows, base, ext_status, ext_pred, y_idx, labels, actions, ev, idx, sims):
    out = {"helpful_promote": [], "unhelpful_promote": [],
           "helpful_demote": [], "unhelpful_demote": []}
    def rec(i):
        c = rows[i]
        return {"complaint_id": c.complaint_id, "date": c.date,
                "true_label": labels[y_idx[i]],
                "pred_label": labels[base["pred"][i]] if base["pred"][i] >= 0 else None,
                "conf": round(float(base["proba"][i].max()), 4),
                "nb_pred": labels[int(ev.nb_pred[i])],
                "nb_share": round(float(ev.nb_share[i]), 3),
                "agree": round(float(ev.agree[i]), 3),
                "top1_sim": round(float(sims[i, 0]), 3),
                "chars": int(base["chars"][i]),
                "text": c.narrative[:260].replace("\n", " ")}
    prom_ok = [i for i in range(len(rows)) if actions[i] == "promote" and base["pred"][i] == y_idx[i]]
    prom_bad = [i for i in range(len(rows)) if actions[i] == "promote" and base["pred"][i] != y_idx[i]]
    dem_ok = [i for i in range(len(rows)) if actions[i] == "demote" and base["pred"][i] != y_idx[i]]
    dem_bad = [i for i in range(len(rows)) if actions[i] == "demote" and base["pred"][i] == y_idx[i]]
    prom_ok.sort(key=lambda i: (-ev.nb_share[i], -ev.top1_sim[i]))
    prom_bad.sort(key=lambda i: (-ev.nb_share[i], -ev.top1_sim[i]))
    dem_ok.sort(key=lambda i: -base["proba"][i].max())
    dem_bad.sort(key=lambda i: -base["proba"][i].max())
    out["helpful_promote"] = [rec(i) for i in prom_ok[:2]]
    out["unhelpful_promote"] = [rec(i) for i in prom_bad[:2]]
    out["helpful_demote"] = [rec(i) for i in dem_ok[:2]]
    out["unhelpful_demote"] = [rec(i) for i in dem_bad[:2]]
    return out


# ------------------------------------------------------------------ 鲁棒性
def robustness_eval(service: TriageService, rows, index, labels, idx_cache=None):
    """在分层子集（每类 100 条）上对 7 组扰动对比基线与扩展。"""
    kinds = ["as_is", "uppercase", "html_entity", "truncate_200",
             "dropout_30", "duplicate_x3", "placeholder_only"]
    lab2i = {l: i for i, l in enumerate(labels)}
    out = {}
    for kind in kinds:
        texts, status, pred, chars, y_idx = [], [], [], [], []
        valid_pos = []
        for i, c in enumerate(rows):
            t = perturb(c.narrative, kind)
            try:
                txt = service.validate({"narrative": t})
            except InputError:
                texts.append(""); chars.append(0); status.append("rejected"); pred.append(-1)
                y_idx.append(lab2i[c.product])
                continue
            texts.append(txt); chars.append(len(txt)); y_idx.append(lab2i[c.product])
            status.append("_"); pred.append(-1); valid_pos.append(len(status) - 1)
        X = service.feature_bank.transform([texts[i] for i in valid_pos])
        P = service.model.predict_proba(X)
        for j, pos in enumerate(valid_pos):
            d = decide(P[j], chars[pos], labels, TAU_AUTO, TAU_REVIEW)
            status[pos] = d.status
            pred[pos] = -1 if d.status == "escalate" else lab2i[d.label]
        y_idx = np.asarray(y_idx, dtype=np.int32); chars = np.asarray(chars)
        pred = np.asarray(pred, dtype=np.int32)
        # 邻居：只对有效行计算
        idx = np.zeros((len(rows), 20), dtype=np.int32)
        sims = np.zeros((len(rows), 20), dtype=np.float32)
        if valid_pos:
            ii, ss = index.neighbors(X, k=20)
            idx[valid_pos] = ii; sims[valid_pos] = ss
        ev = neighbor_evidence(idx, sims, index.y_train, len(labels), pred, k=20)
        ext_st, _ = apply_policy(status, pred, chars, ev, labels,
                                 gamma=SELECTED["gamma"], rho=SELECTED["rho"])
        b = summarize(status, pred, y_idx, [labels[v] for v in y_idx], labels, len(rows))
        e = summarize(ext_st, pred, y_idx, [labels[v] for v in y_idx], labels, len(rows))
        out[kind] = {"baseline": {k: b[k] for k in
                                  ("cost_per_1000", "auto_share", "misroute_rate",
                                   "auto_precision", "review_share", "escalate_share")},
                     "extension": {k: e[k] for k in
                                   ("cost_per_1000", "auto_share", "misroute_rate",
                                    "auto_precision", "review_share", "escalate_share")},
                     "demote": int(sum(1 for x, y in zip(status, ext_st)
                                       if x == "auto" and y == "review")),
                     "promote": int(sum(1 for x, y in zip(status, ext_st)
                                        if x == "review" and y == "auto"))}
    return out


SELECTED = {"k": DEFAULT_K, "gamma": 0.70, "rho": 0.85}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-only", action="store_true")
    args = ap.parse_args()
    t_start = time.perf_counter()
    rows = load_sample()
    sp = split_records(rows)
    tr, dv, te = sp["train"], sp["dev"], sp["test"]
    service = TriageService()
    labels = service.labels
    lab2i = {l: i for i, l in enumerate(labels)}

    # 训练集检索索引（只用 train）
    t0 = time.perf_counter()
    index = RetrievalIndex.from_texts(
        service.feature_bank, [c.narrative for c in tr],
        [c.product for c in tr], labels)
    print(f"[stage5] train={len(tr):,} dev={len(dv):,} test={len(te):,} "
          f"index nnz={index.X_train.nnz:,}", flush=True)

    # ---------------- dev：选参 ----------------
    y_dev = np.array([lab2i[c.product] for c in dv], dtype=np.int32)
    base_dev = baseline_decisions(service, dv, with_validation=True)
    t0 = time.perf_counter()
    ii_d, ss_d = index.neighbors(base_dev["X"], k=max(K_GRID))
    idx_d = np.zeros((len(dv), max(K_GRID)), dtype=np.int32)
    sims_d = np.zeros((len(dv), max(K_GRID)), dtype=np.float32)
    idx_d[base_dev["valid_rows"]] = ii_d
    sims_d[base_dev["valid_rows"]] = ss_d
    print(f"[stage5] dev neighbors {time.perf_counter()-t0:.2f}s", flush=True)
    base_dev["idx20"], base_dev["sims20"] = idx_d, sims_d
    grid = dev_grid(base_dev, index, labels, y_dev)
    best = grid["best"]
    SELECTED.update({"k": int(best["k"]), "gamma": float(best["gamma"]),
                     "rho": float(best["rho"])})
    print("[stage5] dev baseline", json.dumps(grid["baseline"], ensure_ascii=False),
          flush=True)
    print("[stage5] dev selected", SELECTED, "cost", best["cost_per_1000"],
          "auto", best["auto_share"], "mis", best["misroute_rate"],
          "prec", best["auto_precision"], "feasible", grid["n_feasible"], flush=True)

    # kNN-only 分类器（dev）
    ev_d = neighbor_evidence(idx_d, sims_d, index.y_train, len(labels),
                             base_dev["pred"], k=SELECTED["k"])
    knn_dev_acc = float(np.mean(ev_d.nb_pred == y_dev))
    knn_dev_f1 = metrics.macro_f1([labels[v] for v in y_dev],
                                  [labels[int(v)] for v in ev_d.nb_pred], labels=labels)

    result = {
        "meta": {
            "version": "stage5-retrieval-gate-v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "n_train": len(tr), "n_dev": len(dv), "n_test": len(te),
            "tau_auto": TAU_AUTO, "tau_review": TAU_REVIEW,
            "cost_model": COST,
            "policy": "dev grid: minimize dev cost s.t. dev misroute<=baseline "
                      "and dev auto_precision>=baseline",
            "grid": {"k": list(K_GRID), "gamma": list(GAMMA_GRID),
                     "rho": list(RHO_GRID), "n_trials": len(K_GRID) * len(GAMMA_GRID) * len(RHO_GRID)},
        },
        "selected": dict(SELECTED),
        "dev": {
            "baseline": grid["baseline"],
            "n_feasible": grid["n_feasible"],
            "top": grid["top"][:8],
            "selected": best,
            "knn_only": {"accuracy": round(knn_dev_acc, 4),
                         "macro_f1": round(float(knn_dev_f1), 4)},
        },
    }
    if args.dev_only:
        out = config.RESULTS / "stage5_eval.json"
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[stage5] wrote", out, f"{time.perf_counter()-t_start:.1f}s")
        return 0

    # ---------------- test：只评估一次 ----------------
    y_te = np.array([lab2i[c.product] for c in te], dtype=np.int32)
    base_te = baseline_decisions(service, te, with_validation=True)
    t0 = time.perf_counter()
    ii_t, ss_t = index.neighbors(base_te["X"], k=max(K_GRID))
    nb_seconds = time.perf_counter() - t0
    idx_t = np.zeros((len(te), max(K_GRID)), dtype=np.int32)
    sims_t = np.zeros((len(te), max(K_GRID)), dtype=np.float32)
    idx_t[base_te["valid_rows"]] = ii_t
    sims_t[base_te["valid_rows"]] = ss_t
    best_ = SELECTED
    K = best_["k"]; gamma = best_["gamma"]; rho = best_["rho"]
    ev_t = neighbor_evidence(idx_t, sims_t, index.y_train, len(labels), base_te["pred"], k=K)
    st_gate, _ = apply_policy(base_te["status"], base_te["pred"], base_te["chars"],
                              ev_t, labels, gamma=gamma, rho=1.01)
    st_rescue, _ = apply_policy(base_te["status"], base_te["pred"], base_te["chars"],
                                ev_t, labels, gamma=0.0, rho=rho)
    st_both, act_t = apply_policy(base_te["status"], base_te["pred"], base_te["chars"],
                                  ev_t, labels, gamma=gamma, rho=rho)
    y_labels_te = [c.product for c in te]
    base_stat = summarize(base_te["status"], base_te["pred"], y_te, y_labels_te, labels, len(te))
    test_res = {
        "baseline": base_stat,
        "gate_only": summarize(st_gate, base_te["pred"], y_te, y_labels_te, labels, len(te)),
        "rescue_only": summarize(st_rescue, base_te["pred"], y_te, y_labels_te, labels, len(te)),
        "both": summarize(st_both, base_te["pred"], y_te, y_labels_te, labels, len(te)),
        "actions": {"demote": int((act_t == "demote").sum()),
                    "promote": int((act_t == "promote").sum()),
                    "keep": int((act_t == "keep").sum())},
    }
    # 动作质量
    dem = np.where(act_t == "demote")[0]
    pro = np.where(act_t == "promote")[0]
    test_res["action_quality"] = {
        "demote_would_be_misroute": int(sum(1 for i in dem if base_te["pred"][i] != y_te[i])),
        "demote_would_be_correct": int(sum(1 for i in dem if base_te["pred"][i] == y_te[i])),
        "promote_correct": int(sum(1 for i in pro if base_te["pred"][i] == y_te[i])),
        "promote_wrong": int(sum(1 for i in pro if base_te["pred"][i] != y_te[i])),
    }
    test_res["bootstrap"] = paired_bootstrap(base_te["status"], base_te["pred"],
                                             st_both, base_te["pred"], y_te)
    test_res["delta_vs_baseline"] = {
        "cost_per_1000": round(test_res["both"]["cost_per_1000"] - base_stat["cost_per_1000"], 1),
        "cost_pct": round((test_res["both"]["cost_per_1000"] / base_stat["cost_per_1000"] - 1) * 100, 1),
        "auto_share_pp": round(test_res["both"]["auto_share"] - base_stat["auto_share"], 2),
        "misroute_rate_pp": round(test_res["both"]["misroute_rate"] - base_stat["misroute_rate"], 2),
        "auto_precision_pp": round(test_res["both"]["auto_precision"] - base_stat["auto_precision"], 2),
        "review_suggestion_hit_pp": round(test_res["both"]["review_suggestion_hit"] - base_stat["review_suggestion_hit"], 2),
    }
    # kNN-only 分类器（test）
    knn_pred = ev_t.nb_pred
    test_res["knn_only"] = {
        "accuracy": round(float(np.mean(knn_pred == y_te)), 4),
        "macro_f1": round(float(metrics.macro_f1(y_labels_te,
                                                 [labels[int(v)] for v in knn_pred],
                                                 labels=labels)), 4),
    }
    # 证据质量（只在通过校验的行上统计）
    vm = base_te["valid_rows"]
    test_res["retrieval"] = {
        "neighbor_seconds_all": round(nb_seconds, 2),
        "neighbor_ms_per_query": round(nb_seconds / len(vm) * 1000, 3),
        "mean_top1_sim": round(float(sims_t[vm, 0].mean()), 3),
        "median_top1_sim": round(float(np.median(sims_t[vm, 0])), 3),
        "top1_nn_accuracy": round(float(np.mean(index.y_train[idx_t[vm, 0]] == y_te[vm])), 4),
    }
    # 单条在线延迟（含单条稀疏点积）
    lat = []
    for i in range(0, min(60, base_te["X"].shape[0])):
        t0 = time.perf_counter()
        index.neighbor_of_row(base_te["X"][i:i + 1], k=K)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    test_res["retrieval"]["single_query_ms_p50"] = round(lat[len(lat)//2], 2)
    test_res["retrieval"]["single_query_ms_p95"] = round(lat[int(len(lat)*0.95)], 2)

    test_res["subgroups"] = subgroup_stats(te, base_te, st_both, base_te["pred"],
                                           y_te, labels)
    test_res["cases"] = pick_cases(te, base_te, st_both, base_te["pred"], y_te,
                                   labels, act_t, ev_t, idx_t, sims_t)

    # 与阶段四 system_eval.json 对照（验证基线复现）
    se = json.loads((config.RESULTS / "system_eval.json").read_text(encoding="utf-8"))
    test_res["baseline_parity"] = {
        "phase4_auto_share": se["routing"]["auto_share"],
        "recomputed_auto_share": base_stat["auto_share"],
        "phase4_misroute_rate": se["routing"]["misroute_rate"],
        "recomputed_misroute_rate": base_stat["misroute_rate"],
        "phase4_cost_per_1000": se["cost"]["cost_per_1000"],
        "recomputed_cost_per_1000": base_stat["cost_per_1000"],
    }
    # 鲁棒性：分层子集（每类 100 条）
    strat, seen = [], {}
    for c in te:
        if seen.get(c.product, 0) < 100:
            strat.append(c); seen[c.product] = seen.get(c.product, 0) + 1
    test_res["robustness_subset"] = len(strat)
    test_res["robustness"] = robustness_eval(service, strat, index, labels)
    result["test"] = test_res

    out = config.RESULTS / "stage5_eval.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[stage5] test baseline", json.dumps(base_stat, ensure_ascii=False))
    print("[stage5] test both    ", json.dumps(test_res["both"], ensure_ascii=False))
    print("[stage5] delta", json.dumps(test_res["delta_vs_baseline"], ensure_ascii=False))
    print("[stage5] wrote", out, f"{time.perf_counter()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
