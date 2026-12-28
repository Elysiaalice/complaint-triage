# -*- coding: utf-8 -*-
"""阶段五扩展（检索近邻证据门控/回升）的单元与集成测试。"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy import sparse as sp

from cfpb_triage.retrieval import (RetrievalIndex, apply_policy,
                                   neighbor_evidence)
from cfpb_triage.service import TriageService
from test_service import build_artifact


def toy_index():
    """3 个训练样本的玩具索引：类 0 的两个向量 e1, e2；类 1 的 e3。"""
    X = sp.csr_matrix(np.array([[1.0, 0.0, 0.0],
                                [0.0, 1.0, 0.0],
                                [0.0, 0.0, 1.0]], dtype=np.float32))
    y = np.array([0, 0, 1], dtype=np.int32)
    return RetrievalIndex(X, y, ["alpha", "beta"])


class TestNeighborEvidence(unittest.TestCase):
    def test_neighbors_sorted_and_cosine(self):
        idx_obj = toy_index()
        q = sp.csr_matrix(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
        idx, sims = idx_obj.neighbors(q, k=2)
        self.assertEqual(idx.shape, (1, 2))
        self.assertEqual(int(idx[0, 0]), 0)
        self.assertAlmostEqual(float(sims[0, 0]), 1.0, places=5)
        self.assertGreaterEqual(float(sims[0, 0]), float(sims[0, 1]))

    def test_single_row_matches_batch(self):
        idx_obj = toy_index()
        q = sp.csr_matrix(np.array([[0.8, 0.2, 0.0]], dtype=np.float32))
        ib, sb = idx_obj.neighbors(q, k=3)
        ir, sr = idx_obj.neighbor_of_row(q, k=3)
        self.assertTrue(np.array_equal(ib[0], ir))
        self.assertTrue(np.allclose(sb[0], sr, atol=1e-6))

    def test_weighted_vote_prefers_high_similarity(self):
        idx = np.array([[0, 1, 2]])
        sims = np.array([[0.9, 0.1, 0.2]])
        y_train = np.array([0, 1, 1])
        ev = neighbor_evidence(idx, sims, y_train, n_classes=2,
                               pred_idx=np.array([0]), k=3)
        self.assertEqual(int(ev.nb_pred[0]), 0)
        self.assertAlmostEqual(float(ev.agree[0]), 0.9 / 1.2, places=5)
        self.assertAlmostEqual(float(ev.nb_share[0]), 0.9 / 1.2, places=5)

    def test_zero_similarities_fall_back_to_uniform(self):
        idx = np.array([[0, 1, 2]])
        sims = np.zeros((1, 3))
        y_train = np.array([0, 0, 1])
        ev = neighbor_evidence(idx, sims, y_train, n_classes=2,
                               pred_idx=np.array([0]), k=3)
        self.assertEqual(int(ev.nb_pred[0]), 0)
        self.assertAlmostEqual(float(ev.nb_share[0]), 2 / 3, places=5)
        self.assertAlmostEqual(float(ev.agree[0]), 2 / 3, places=5)

    def test_pred_absent_gives_zero_agree(self):
        idx = np.array([[0, 1, 2]])
        sims = np.ones((1, 3))
        y_train = np.array([0, 0, 1])
        ev = neighbor_evidence(idx, sims, y_train, n_classes=2,
                               pred_idx=np.array([-1]), k=3)
        self.assertEqual(float(ev.agree[0]), 0.0)


class TestPolicy(unittest.TestCase):
    def make_ev(self, agree, nb_pred, nb_share):
        from cfpb_triage.retrieval import NeighborEvidence
        return NeighborEvidence(
            agree=np.array([agree], dtype=float), nb_pred=np.array([nb_pred]),
            nb_share=np.array([nb_share], dtype=float), top1_sim=np.array([0.5]))

    def test_demote_auto_when_low_agreement(self):
        ev = self.make_ev(agree=0.40, nb_pred=1, nb_share=0.60)
        st, act = apply_policy(["auto"], np.array([0]), np.array([300]), ev,
                               ["alpha", "beta"], gamma=0.70, rho=0.85)
        self.assertEqual(st, ["review"])
        self.assertEqual(act[0], "demote")

    def test_keep_auto_when_agreement_above_gamma(self):
        ev = self.make_ev(agree=0.80, nb_pred=0, nb_share=0.80)
        st, act = apply_policy(["auto"], np.array([0]), np.array([300]), ev,
                               ["alpha", "beta"], gamma=0.70, rho=0.85)
        self.assertEqual(st, ["auto"])
        self.assertEqual(act[0], "keep")

    def test_promote_review_with_consensus(self):
        ev = self.make_ev(agree=0.90, nb_pred=0, nb_share=0.90)
        st, act = apply_policy(["review"], np.array([0]), np.array([300]), ev,
                               ["alpha", "beta"], gamma=0.70, rho=0.85)
        self.assertEqual(st, ["auto"])
        self.assertEqual(act[0], "promote")

    def test_no_promote_for_other_class(self):
        ev = self.make_ev(agree=0.95, nb_pred=1, nb_share=0.95)
        st, act = apply_policy(["review"], np.array([1]), np.array([300]), ev,
                               ["alpha", "other"], gamma=0.70, rho=0.85)
        self.assertEqual(st, ["review"])
        self.assertEqual(act[0], "keep")

    def test_no_promote_for_short_text(self):
        ev = self.make_ev(agree=0.95, nb_pred=0, nb_share=0.95)
        st, act = apply_policy(["review"], np.array([0]), np.array([50]), ev,
                               ["alpha", "beta"], gamma=0.70, rho=0.85)
        self.assertEqual(st, ["review"])
        self.assertEqual(act[0], "keep")

    def test_rejected_and_escalate_untouched(self):
        ev = self.make_ev(agree=0.0, nb_pred=0, nb_share=0.0)
        st, act = apply_policy(["rejected", "escalate"], np.array([-1, -1]),
                               np.array([0, 100]), ev, ["alpha", "beta"],
                               gamma=0.70, rho=0.85)
        self.assertEqual(st, ["rejected", "escalate"])
        self.assertTrue(all(a == "keep" for a in act))

    def test_gamma_zero_disables_demote(self):
        ev = self.make_ev(agree=0.10, nb_pred=1, nb_share=0.90)
        st, act = apply_policy(["auto"], np.array([0]), np.array([300]), ev,
                               ["alpha", "beta"], gamma=0.0, rho=0.85)
        self.assertEqual(st, ["auto"])
        self.assertEqual(act[0], "keep")

    def test_rho_above_one_disables_promote(self):
        ev = self.make_ev(agree=0.95, nb_pred=0, nb_share=0.95)
        st, act = apply_policy(["review"], np.array([0]), np.array([300]), ev,
                               ["alpha", "beta"], gamma=0.70, rho=1.01)
        self.assertEqual(st, ["review"])
        self.assertEqual(act[0], "keep")


class TestRetrievalIndexPersistence(unittest.TestCase):
    def test_save_and_load_roundtrip(self):
        idx_obj = toy_index()
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "idx.npz"
            idx_obj.save(p)
            loaded = RetrievalIndex.load(p)
        self.assertEqual(loaded.labels, idx_obj.labels)
        self.assertTrue(np.array_equal(loaded.y_train, idx_obj.y_train))
        self.assertTrue(np.array_equal(loaded.X_train.toarray(),
                                       idx_obj.X_train.toarray()))


class TestServiceIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.art = build_artifact(Path(cls.tmp.name))
        cls.svc_base = TriageService(cls.art)
        X = cls.svc_base.feature_bank.transform(
            ["my credit report shows an account that is not mine and the bureau "
             "refuses to remove it after three disputes"] * 10
            + ["a debt collector keeps calling me about a debt that i already paid"] * 10)
        labels = cls.svc_base.labels
        lab2i = {l: i for i, l in enumerate(labels)}
        y = np.array([lab2i["credit_reporting"]] * 10 + [lab2i["debt_collection"]] * 10)
        cls.index = RetrievalIndex(X, y, labels)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_default_service_unchanged_without_index(self):
        q = {"narrative": "my credit report shows an account that is not mine and the "
                          "bureau refuses to remove it after three disputes"}
        out = self.svc_base.triage(q)
        self.assertIsNone(self.svc_base.retrieval_index)
        self.assertNotIn("近邻证据", " ".join(out["reasons"]))

    def test_enabled_service_demotes_when_gate_forces(self):
        # gamma=1.01 强制任何 auto 都触发门控，验证扩展路径与理由字段
        svc = TriageService(self.art, retrieval_index=self.index,
                            retrieval_gate={"k": 3, "gamma": 1.01, "rho": 0.85})
        out = svc.triage({"narrative": "my credit report shows an account that is not mine "
                                       "and the bureau refuses to remove it after three disputes"})
        self.assertEqual(out["status"], "review")
        self.assertEqual(out["desk"], "人工复核台")
        self.assertIn("近邻证据", " ".join(out["reasons"]))
        self.assertEqual(out["model_version"], "test-v0")


if __name__ == "__main__":
    unittest.main()
