# -*- coding: utf-8 -*-
"""阶段五扩展：基于训练集近邻证据的选择性分诊（Retrieval-Augmented Selective Triage）。

基线系统（阶段四）只用一个线性 SVM 的 softmax 伪概率决定 auto / review / escalate。
本模块在其上叠加一层“检索证据”：

  * 索引：用冻结的 TF-IDF 特征（仅 train 拟合）表示 train 叙述，L2 归一后余弦相似度
    等于内积；每条查询检索训练集中最相似的 k 条已标注投诉；
  * 门控（demote）：基线判 auto 但 k 个近邻中与预测同标签的加权占比 < gamma 时，
    降级为 review（把可疑的自动派单交回人工）；
  * 回升（promote）：基线判 review、预测标签非 other、叙述长度 ≥ 80，且近邻加权
    投票的 top-1 与预测一致、其占比 ≥ rho 时，升级为 auto（把高一致性的复核单
    交给自动队列）。

规则只在 dev 上选参，test 只评估一次。模块只依赖 numpy / scipy，不依赖 sklearn 模型。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
from scipy import sparse as sp

DEFAULT_K = 20
DEFAULT_GAMMA = 0.70      # 近邻一致率低于此值：auto -> review
DEFAULT_RHO = 0.85        # 近邻投票占比达到此值且与预测一致：review -> auto
MIN_CHARS_FOR_PROMOTE = 80
FORBIDDEN_PROMOTE_LABELS = ("other",)


@dataclass
class NeighborEvidence:
    """每条查询的近邻证据（与输入等长的一维数组）。"""
    agree: np.ndarray       # 近邻加权票中，与基线预测标签一致的比例
    nb_pred: np.ndarray     # 近邻加权投票的 top-1 类别下标
    nb_share: np.ndarray    # 近邻加权投票 top-1 的占比
    top1_sim: np.ndarray    # 最近邻余弦相似度


def neighbor_evidence(idx: np.ndarray, sims: np.ndarray,
                      y_train: np.ndarray, n_classes: int,
                      pred_idx: np.ndarray | None = None,
                      k: int = DEFAULT_K) -> NeighborEvidence:
    """由 top-K 邻居下标/相似度计算加权投票证据。

    idx, sims: (n, >=k)；权重取 max(sim, 0)，若一行全为 0 则退化为等权。
    pred_idx: 基线预测的类别下标；-1 表示无建议（escalate）。
    """
    if idx.shape[1] < k:
        raise ValueError(f"邻居数组列数 {idx.shape[1]} 小于 k={k}")
    ii = idx[:, :k]
    ss = np.maximum(sims[:, :k].astype(np.float64), 0.0)
    row_sum = ss.sum(axis=1)
    w = np.where(row_sum[:, None] > 0, ss, 1.0 / k)
    nb_y = y_train[ii]                              # (n, k)
    votes = np.zeros((idx.shape[0], n_classes), dtype=np.float64)
    for c in range(n_classes):
        votes[:, c] = (w * (nb_y == c)).sum(axis=1)
    total = np.maximum(votes.sum(axis=1), 1e-12)
    nb_pred = votes.argmax(axis=1)
    nb_share = votes.max(axis=1) / total
    if pred_idx is None:
        agree = np.zeros(idx.shape[0], dtype=np.float64)
    else:
        valid = pred_idx >= 0
        agree = np.zeros(idx.shape[0], dtype=np.float64)
        rows = np.flatnonzero(valid)
        agree[rows] = votes[rows, pred_idx[rows]] / total[rows]
    return NeighborEvidence(agree=agree, nb_pred=nb_pred, nb_share=nb_share,
                            top1_sim=sims[:, 0].astype(np.float64))


def apply_policy(status: Sequence[str], pred_idx: np.ndarray, chars: np.ndarray,
                 ev: NeighborEvidence, labels: Sequence[str],
                 gamma: float = DEFAULT_GAMMA, rho: float = DEFAULT_RHO,
                 min_chars: int = MIN_CHARS_FOR_PROMOTE) -> Tuple[List[str], np.ndarray]:
    """在基线路由结果上应用“门控 + 回升”。

    status 可含 rejected（输入校验失败），此类样本保持不动。
    返回 (新状态列表, 动作数组: keep / demote / promote)。
    """
    out = list(status)
    actions = np.full(len(out), "keep", dtype=object)
    for i, st in enumerate(status):
        if st == "auto" and gamma > 0 and ev.agree[i] < gamma:
            out[i] = "review"
            actions[i] = "demote"
        elif (st == "review" and rho <= 1.0 and pred_idx[i] >= 0
              and labels[pred_idx[i]] not in FORBIDDEN_PROMOTE_LABELS
              and chars[i] >= min_chars
              and ev.nb_pred[i] == pred_idx[i]
              and ev.nb_share[i] >= rho):
            out[i] = "auto"
            actions[i] = "promote"
    return out, actions


class RetrievalIndex:
    """训练集 TF-IDF 矩阵上的余弦近邻索引（无参数、无监督训练）。"""

    def __init__(self, X_train: sp.csr_matrix, y_train: np.ndarray,
                 labels: Sequence[str]) -> None:
        self.X_train = X_train.tocsr().astype(np.float32)
        self.y_train = np.asarray(y_train, dtype=np.int32)
        self.labels = list(labels)

    @classmethod
    def from_texts(cls, feature_bank, texts: Sequence[str],
                   labels_true: Sequence[str], labels: Sequence[str]) -> "RetrievalIndex":
        X = feature_bank.transform(texts)
        lab2i = {l: i for i, l in enumerate(labels)}
        y = np.asarray([lab2i[v] for v in labels_true], dtype=np.int32)
        return cls(X, y, labels)

    def neighbors(self, X_query: sp.csr_matrix, k: int = DEFAULT_K,
                  chunk: int = 512) -> Tuple[np.ndarray, np.ndarray]:
        """返回每条查询的 top-k 训练邻居下标与余弦相似度（按相似度降序）。"""
        Xq = X_query.tocsr().astype(np.float32)
        n = Xq.shape[0]
        if k > self.X_train.shape[0]:
            raise ValueError("k 大于训练集条数")
        idx = np.zeros((n, k), dtype=np.int32)
        sims = np.zeros((n, k), dtype=np.float32)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            S = Xq[s:e] @ self.X_train.T
            D = S.toarray().astype(np.float32) if sp.issparse(S) else np.asarray(S, dtype=np.float32)
            part = np.argpartition(-D, kth=k - 1, axis=1)[:, :k]
            rows = np.arange(e - s)[:, None]
            val = D[rows, part]
            order = np.argsort(-val, axis=1)
            idx[s:e] = part[rows, order]
            sims[s:e] = val[rows, order]
        return idx, sims

    def neighbor_of_row(self, row: sp.csr_matrix, k: int = DEFAULT_K) -> Tuple[np.ndarray, np.ndarray]:
        """单条查询的 top-k 邻居（用于在线服务，1×V 稀疏行）。"""
        S = self.X_train @ row.T
        D = (S.toarray() if sp.issparse(S) else np.asarray(S)).ravel().astype(np.float32)
        setk = min(k, D.shape[0])
        part = np.argpartition(-D, kth=setk - 1)[:setk]
        order = np.argsort(-D[part])
        return part[order].astype(np.int32), D[part][order].astype(np.float32)

    # ---------------------------------------------------------- 持久化
    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            data=self.X_train.data, indices=self.X_train.indices,
            indptr=self.X_train.indptr, shape=np.asarray(self.X_train.shape),
            y_train=self.y_train, labels=np.asarray(self.labels, dtype=object))

    @classmethod
    def load(cls, path: Path | str) -> "RetrievalIndex":
        z = np.load(Path(path), allow_pickle=True)
        X = sp.csr_matrix((z["data"], z["indices"], z["indptr"]),
                          shape=tuple(int(v) for v in z["shape"]))
        return cls(X, z["y_train"].astype(np.int32),
                   [str(v) for v in z["labels"].tolist()])


def index_summary(y_train: np.ndarray, labels: Sequence[str]) -> dict:
    """索引构成：训练集类别分布（用于报告的数据描述）。"""
    counts = {labels[i]: int((y_train == i).sum()) for i in range(len(labels))}
    return {"n_train": int(len(y_train)), "class_counts": counts}
