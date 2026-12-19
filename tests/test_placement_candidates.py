"""0.39.83 Task 3：模型级心跳、候选过滤与动态打分纯函数测试。

覆盖：
- 心跳 5s 目标节拍/15s 失效/未来 5s 容差；缺字段与非法字段不伪造 0、不可选；
- 冷节点显式 available=true/active=queue=0 且能力标志齐全可成为候选；
- 候选过滤：服务器/域/模型启用、drain、Agent/token、reserved、adopt 能力、
  输入数据位置硬约束；
- 动态打分：等待压力、剩余有效容量、最老等待，热租约仅在平局加分；
  A 热 B 冷不形成永久粘滞，持续请求可激活 B；无服务器 ID/IP/固定比例分支。
"""
import copy
import random
import unittest

import placement


NOW = 1000.0


def _cand(**overrides):
    """构造完整合法候选（默认冷节点显式可用）。"""
    c = {
        "server_id": "srv-a",
        "domain": "IMG",
        "model": "qwen",
        "group_id": "grp-0000000000000000000000000000000000000001",
        "gpus": [0],
        "capacity": 1,
        "effective_workers": 1,
        "remaining_capacity": 1,
        "hot": False,
        "active": 0,
        "queue": 0,
        "oldest_wait_s": 0.0,
        "workers": 1,
        "available": True,
        "loaded": False,
        "actual_gpus": [0],
        "placement_adopt": 1,
        "center_placement": 1,
        "updated": NOW,
        "server_enabled": True,
        "domain_enabled": True,
        "model_enabled": True,
        "drain": False,
        "agent_online": True,
        "token_ok": True,
        "reserved_gpus": [],
        "data_allowed": True,
    }
    c.update(overrides)
    return c


def _hb(**overrides):
    """构造 §12.4 形态心跳元素（不含 updated/候选元数据）。"""
    h = {
        "model": "vl",
        "group_id": "grp-vl-1",
        "active": 0,
        "queue": 0,
        "oldest_wait_s": 0.0,
        "workers": 1,
        "available": True,
        "loaded": False,
        "actual_gpus": [0],
        "placement_adopt": 1,
        "center_placement": 1,
    }
    h.update(overrides)
    return h


class ModelHeartbeatContractTests(unittest.TestCase):
    def test_constants_are_5s_tick_15s_ttl_5s_future_tolerance(self):
        self.assertEqual(placement.HEARTBEAT_INTERVAL_S, 5.0)
        self.assertEqual(placement.HEARTBEAT_TTL_S, 15.0)
        self.assertEqual(placement.HEARTBEAT_FUTURE_TOLERANCE_S, 5.0)

    def test_freshness_boundaries(self):
        for updated in (NOW, NOW - 15.0, NOW + 5.0, NOW - 0.1, NOW + 4.9):
            with self.subTest(updated=updated):
                self.assertTrue(placement.model_heartbeat_fresh(updated, NOW))
        for updated in (NOW - 15.001, NOW - 30.0, NOW + 5.001, NOW + 60.0,
                        None, True, False, "1000", float("nan"),
                        float("inf"), float("-inf"), 10**400):
            with self.subTest(updated=updated):
                self.assertFalse(
                    placement.model_heartbeat_fresh(updated, NOW))

    def test_parse_accepts_complete_cold_and_warm_entries(self):
        cold = placement.parse_model_heartbeat(_hb())
        self.assertIsNotNone(cold)
        self.assertEqual(cold["model"], "vl")
        self.assertEqual(cold["group_id"], "grp-vl-1")
        self.assertEqual(cold["active"], 0)
        self.assertEqual(cold["queue"], 0)
        self.assertEqual(cold["oldest_wait_s"], 0.0)
        self.assertEqual(cold["workers"], 1)
        self.assertIs(cold["available"], True)
        self.assertIs(cold["loaded"], False)
        self.assertEqual(cold["actual_gpus"], [0])
        self.assertEqual(cold["placement_adopt"], 1)
        self.assertEqual(cold["center_placement"], 1)
        warm = placement.parse_model_heartbeat(_hb(
            loaded=True, active=1, queue=2, oldest_wait_s=3.5,
            actual_gpus=[1, 0, 1], workers=4))
        self.assertIsNotNone(warm)
        self.assertEqual(warm["actual_gpus"], [0, 1])
        self.assertEqual(warm["oldest_wait_s"], 3.5)
        self.assertIs(warm["loaded"], True)

    def test_parse_rejects_missing_or_invalid_control_fields_without_fake_zero(self):
        required = (
            "model", "group_id", "active", "queue", "oldest_wait_s",
            "workers", "available", "loaded", "actual_gpus",
            "placement_adopt", "center_placement",
        )
        for field in required:
            with self.subTest(missing=field):
                h = _hb()
                h.pop(field)
                self.assertIsNone(placement.parse_model_heartbeat(h))
        invalid_values = {
            "model": ["", 1, None, True],
            "group_id": ["", " bad", "bad id", "x" * 65, None, 1],
            "active": [-1, True, "0", 1.5, None],
            "queue": [-1, False, "0", 0.5, None],
            "oldest_wait_s": [-0.1, True, "0", float("nan"),
                              float("inf"), None],
            "workers": [0, -1, True, "1", 1.5, None],
            "available": [1, 0, "true", None],
            "loaded": [1, 0, "false", None],
            "actual_gpus": ["0", [-1], [True], [0.5], None],
            "placement_adopt": [-1, 2, True, "1", None],
            "center_placement": [-1, 2, False, "1", None],
        }
        for field, values in invalid_values.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    h = _hb()
                    h[field] = value
                    self.assertIsNone(placement.parse_model_heartbeat(h))

    def test_selectable_requires_fresh_available_and_both_capabilities(self):
        h = _hb()
        self.assertIsNotNone(
            placement.selectable_model_heartbeat(h, NOW, NOW))
        self.assertIsNotNone(placement.selectable_model_heartbeat(
            h, NOW - 15.0, NOW))
        self.assertIsNotNone(placement.selectable_model_heartbeat(
            h, NOW + 5.0, NOW))
        self.assertIsNone(placement.selectable_model_heartbeat(
            h, NOW + 5.01, NOW))
        self.assertIsNone(placement.selectable_model_heartbeat(
            h, NOW - 15.01, NOW))
        self.assertIsNone(placement.selectable_model_heartbeat(
            h, NOW + 5.01, NOW))
        for bad in (_hb(available=False), _hb(available=1),
                    _hb(placement_adopt=0), _hb(center_placement=0),
                    _hb(placement_adopt=True)):
            with self.subTest(bad=bad):
                self.assertIsNone(
                    placement.selectable_model_heartbeat(bad, NOW, NOW))


class CandidateFilterTests(unittest.TestCase):
    def test_same_domain_gid_multiple_models_parse_and_filter_independently(self):
        gid = placement.make_group_id("IMG", [0])
        hb_a = placement.parse_model_heartbeat(
            _hb(model="qwen", group_id=gid, workers=1))
        hb_b = placement.parse_model_heartbeat(
            _hb(model="zimage", group_id=gid, workers=2))
        self.assertIsNotNone(hb_a)
        self.assertIsNotNone(hb_b)
        self.assertEqual(hb_a["group_id"], hb_b["group_id"])
        self.assertEqual((hb_a["model"], hb_b["model"]), ("qwen", "zimage"))
        cands = [
            _cand(model="qwen", group_id=gid, workers=1, capacity=1,
                  effective_workers=1, remaining_capacity=1),
            _cand(model="zimage", group_id=gid, workers=2, capacity=2,
                  effective_workers=2, remaining_capacity=2),
        ]
        valid = placement.filter_candidates(cands, NOW)
        self.assertEqual({c["model"] for c in valid}, {"qwen", "zimage"})
        self.assertEqual({c["group_id"] for c in valid}, {gid})
        self.assertEqual(
            {c["model"]: c["workers"] for c in valid},
            {"qwen": 1, "zimage": 2})

    def test_cold_node_explicit_zero_passes_filter(self):
        out = placement.filter_candidates([_cand()], NOW)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["server_id"], "srv-a")

    def test_all_filters_are_hard_constraints(self):
        bad_cases = [
            ("server disabled", {"server_enabled": False}),
            ("server enabled invalid", {"server_enabled": 1}),
            ("domain disabled", {"domain_enabled": False}),
            ("model disabled", {"model_enabled": False}),
            ("drain", {"drain": True}),
            ("drain invalid 0", {"drain": 0}),
            ("drain nonbool int", {"drain": 1}),
            ("drain nonbool str", {"drain": "false"}),
            ("drain None", {"drain": None}),
            ("agent offline", {"agent_online": False}),
            ("token missing", {"token_ok": False}),
            ("adopt capability missing", {"placement_adopt": 0}),
            ("center placement missing", {"center_placement": 0}),
            ("model unavailable", {"available": False}),
            ("reserved group gpu", {"reserved_gpus": [0]}),
            ("data disallowed", {"data_allowed": False}),
        ]
        for name, override in bad_cases:
            with self.subTest(case=name):
                self.assertEqual(
                    placement.filter_candidates([_cand(**override)], NOW), [])
        # 未命中请求的保留卡、其它服务器保留卡不影响
        self.assertEqual(len(placement.filter_candidates(
            [_cand(reserved_gpus=[1])], NOW)), 1)
        self.assertEqual(len(placement.filter_candidates(
            [_cand(reserved_gpus=[2], gpus=[0], actual_gpus=[0])], NOW)), 1)

    def test_missing_filter_control_fields_fail_closed(self):
        for field in ("server_id", "domain", "model", "group_id", "updated",
                      "server_enabled", "domain_enabled", "model_enabled",
                      "drain", "agent_online", "token_ok", "reserved_gpus",
                      "data_allowed", "gpus", "available"):
            with self.subTest(missing=field):
                c = _cand()
                c.pop(field)
                self.assertEqual(placement.filter_candidates([c], NOW), [])

    def test_invalid_reserved_gpus_and_data_flags_fail_closed(self):
        for value in (None, "0", 0, [True], [-1], ["0"]):
            with self.subTest(reserved=value):
                self.assertEqual(placement.filter_candidates(
                    [_cand(reserved_gpus=value)], NOW), [])
        for value in (None, 0, "true", 1):
            with self.subTest(data_allowed=value):
                self.assertEqual(placement.filter_candidates(
                    [_cand(data_allowed=value)], NOW), [])

    def test_input_location_is_hard_constraint(self):
        a = _cand(server_id="srv-a")
        b = _cand(server_id="srv-b")
        out = placement.filter_candidates(
            [a, b], NOW, input_servers={"srv-a"})
        self.assertEqual([c["server_id"] for c in out], ["srv-a"])
        out = placement.filter_candidates(
            [a, b], NOW, input_servers={"srv-b"})
        self.assertEqual([c["server_id"] for c in out], ["srv-b"])
        # 请求绑定输入但位置未知：fail-closed，不去任一节点
        self.assertEqual(
            placement.filter_candidates([a, b], NOW, input_servers=set()), [])
        # None 表示无输入数据位置约束
        self.assertEqual(len(placement.filter_candidates([a, b], NOW)), 2)
        # 字符串按单个 server_id 处理，不得按字符拆
        out = placement.filter_candidates(
            [a, b], NOW, input_servers="srv-b")
        self.assertEqual([c["server_id"] for c in out], ["srv-b"])
        self.assertEqual(placement.filter_candidates(
            [a, b], NOW, input_servers="srv-a"), [a])

    def test_missing_or_invalid_heartbeat_fields_never_fake_zero_in_candidates(self):
        cases = [
            {"active": -1}, {"queue": True}, {"oldest_wait_s": None},
            {"workers": 0}, {"available": 0}, {"loaded": "no"},
            {"actual_gpus": [True]}, {"placement_adopt": None},
            {"center_placement": 2}, {"updated": NOW - 15.01},
            {"updated": NOW + 5.01},
        ]
        for override in cases:
            with self.subTest(override=override):
                self.assertEqual(
                    placement.filter_candidates([_cand(**override)], NOW), [])

    def test_capacity_zero_or_missing_is_not_selectable(self):
        self.assertEqual(placement.filter_candidates(
            [_cand(active=1, workers=1, capacity=1,
                   effective_workers=1, remaining_capacity=0)], NOW), [])
        self.assertEqual(placement.filter_candidates(
            [_cand(remaining_capacity=-1)], NOW), [])
        self.assertEqual(placement.filter_candidates(
            [_cand(remaining_capacity=True)], NOW), [])

    def test_inflated_effective_workers_or_remaining_capacity_rejected(self):
        # effective_workers 不得超过 min(workers, capacity)
        self.assertEqual(placement.filter_candidates(
            [_cand(workers=4, capacity=2, effective_workers=4,
                   remaining_capacity=2)], NOW), [])
        self.assertEqual(placement.filter_candidates(
            [_cand(workers=4, capacity=2, effective_workers=3,
                   remaining_capacity=2)], NOW), [])
        # remaining_capacity 不得超过 effective_workers - active
        self.assertEqual(placement.filter_candidates(
            [_cand(workers=4, capacity=4, active=2,
                   effective_workers=4, remaining_capacity=3)], NOW), [])
        # 缺失 effective_workers 时按 min(workers, capacity) 推导后同样校验
        c = _cand(workers=4, capacity=2, active=0, remaining_capacity=3)
        c.pop("effective_workers")
        self.assertEqual(placement.filter_candidates([c], NOW), [])
        # 合法上限内仍可通过
        ok = _cand(workers=4, capacity=2, active=0,
                   effective_workers=2, remaining_capacity=2)
        self.assertEqual(len(placement.filter_candidates([ok], NOW)), 1)
        ok2 = _cand(workers=4, capacity=4, active=2,
                    effective_workers=4, remaining_capacity=2)
        self.assertEqual(len(placement.filter_candidates([ok2], NOW)), 1)

    def test_rank_does_not_mutate_candidates(self):
        cands = [_cand(), _cand(server_id="srv-b", group_id="grp-b")]
        before = copy.deepcopy(cands)
        out = placement.rank_candidates(cands, NOW)
        self.assertEqual(cands, before)
        self.assertEqual(len(out), 2)


class CandidateRankingTests(unittest.TestCase):
    def test_lower_wait_pressure_wins(self):
        a = _cand(server_id="srv-a", active=1, queue=3, workers=4,
                  capacity=4, effective_workers=4, remaining_capacity=3)
        b = _cand(server_id="srv-b", active=1, queue=1, workers=4,
                  capacity=4, effective_workers=4, remaining_capacity=3)
        out = placement.rank_candidates([a, b], NOW)
        self.assertEqual([c["server_id"] for c in out], ["srv-b", "srv-a"])

    def test_fullest_filling_group_wins_over_other_filling_group(self):
        # 新填满策略：两组都已有占用时优先剩余更少（更快填满）的组
        a = _cand(server_id="srv-a", active=1, queue=1, workers=2,
                  capacity=2, effective_workers=2, remaining_capacity=1)
        b = _cand(server_id="srv-b", active=2, queue=2, workers=4,
                  capacity=4, effective_workers=4, remaining_capacity=2)
        out = placement.rank_candidates([a, b], NOW)
        self.assertEqual([c["server_id"] for c in out], ["srv-a", "srv-b"])
        # 全部空闲时才按容量大者优先
        c = _cand(server_id="srv-a", active=0, queue=0, workers=2,
                  capacity=2, effective_workers=2, remaining_capacity=2)
        d = _cand(server_id="srv-b", active=0, queue=0, workers=4,
                  capacity=4, effective_workers=4, remaining_capacity=4)
        out = placement.rank_candidates([c, d], NOW)
        self.assertEqual([x["server_id"] for x in out], ["srv-b", "srv-a"])

    def test_lower_oldest_wait_wins_after_pressure_and_capacity(self):
        a = _cand(server_id="srv-a", active=0, queue=1, workers=2,
                  capacity=2, effective_workers=2, remaining_capacity=2,
                  oldest_wait_s=5.0)
        b = _cand(server_id="srv-b", active=0, queue=1, workers=2,
                  capacity=2, effective_workers=2, remaining_capacity=2,
                  oldest_wait_s=1.0)
        out = placement.rank_candidates([a, b], NOW)
        self.assertEqual([c["server_id"] for c in out], ["srv-b", "srv-a"])

    def test_started_group_is_sticky_and_hot_only_ties(self):
        cold = _cand(server_id="srv-cold", hot=False, loaded=False)
        hot = _cand(server_id="srv-hot", hot=True, loaded=True)
        # 完全平局时热卡优先
        out = placement.rank_candidates([cold, hot], NOW)
        self.assertEqual([c["server_id"] for c in out],
                         ["srv-hot", "srv-cold"])
        # 热卡仍有剩余容量：即使压力更高也继续优先填满，不分散到冷卡
        hot_busy = _cand(server_id="srv-hot", hot=True, loaded=True,
                         active=1, queue=1, workers=2, capacity=2,
                         effective_workers=2, remaining_capacity=1)
        cold_idle = _cand(server_id="srv-cold", hot=False, loaded=False,
                          active=0, queue=0, workers=2, capacity=2,
                          effective_workers=2, remaining_capacity=2)
        out = placement.rank_candidates([cold_idle, hot_busy], NOW)
        self.assertEqual([c["server_id"] for c in out],
                         ["srv-hot", "srv-cold"])
        # 已占用组优先于冷组，且剩余更小的组更快填满优先
        hot_small = _cand(server_id="srv-hot", hot=True, loaded=True,
                          active=1, queue=1, workers=2, capacity=2,
                          effective_workers=2, remaining_capacity=1)
        cold_big = _cand(server_id="srv-cold", hot=False, loaded=False,
                         active=2, queue=2, workers=4, capacity=4,
                         effective_workers=4, remaining_capacity=2)
        out = placement.rank_candidates([cold_big, hot_small], NOW)
        self.assertEqual([c["server_id"] for c in out],
                         ["srv-hot", "srv-cold"])
        # 同层剩余容量/压力相同时，最老等待更短者优先（公平）
        hot_oldest = _cand(server_id="srv-hot", hot=True, loaded=True,
                           active=0, queue=1, workers=2, capacity=2,
                           effective_workers=2, remaining_capacity=2,
                           oldest_wait_s=9.0)
        cold_fresh = _cand(server_id="srv-cold", hot=False, loaded=False,
                           active=0, queue=1, workers=2, capacity=2,
                           effective_workers=2, remaining_capacity=2,
                           oldest_wait_s=1.0)
        out = placement.rank_candidates([hot_oldest, cold_fresh], NOW)
        self.assertEqual([c["server_id"] for c in out],
                         ["srv-cold", "srv-hot"])

    def test_started_group_fills_to_capacity_before_next_group(self):
        # A 组容量 2：连续请求先填满 A（1/2、2/2）后才切到 B
        a = _cand(server_id="srv-a", hot=True, loaded=True, active=0,
                  queue=0, workers=2, capacity=2, effective_workers=2,
                  remaining_capacity=2)
        b = _cand(server_id="srv-b", hot=False, loaded=False, active=0,
                  queue=0, workers=1, capacity=1, effective_workers=1,
                  remaining_capacity=1)
        state = [a, b]
        picked = []
        for step in range(3):
            for c in state:
                c["remaining_capacity"] = max(
                    0, c["effective_workers"] - c["active"])
            ranked = placement.rank_candidates(state, NOW + step)
            self.assertTrue(ranked)
            chosen = ranked[0]
            picked.append(chosen["server_id"])
            for c in state:
                if (c["server_id"] == chosen["server_id"]
                        and c["group_id"] == chosen["group_id"]):
                    c["active"] += 1
        self.assertEqual(picked, ["srv-a", "srv-a", "srv-b"])

    def test_two_to_one_capacity_ratio_is_natural_not_fixed_branch(self):
        # A 两个独立等效单卡组，B 一个等效单卡组；无任何 2:1 硬编码，
        # 仅因容量/已满与动态压力自然得到 2:1。
        def run(ids):
            groups = [
                _cand(server_id=ids[0], group_id="grp-a0", active=0,
                      workers=1, capacity=1, effective_workers=1,
                      remaining_capacity=1),
                _cand(server_id=ids[0], group_id="grp-a1", active=0,
                      workers=1, capacity=1, effective_workers=1,
                      remaining_capacity=1),
                _cand(server_id=ids[1], group_id="grp-b0", active=0,
                      workers=1, capacity=1, effective_workers=1,
                      remaining_capacity=1),
            ]
            counts = {ids[0]: 0, ids[1]: 0}
            for step in range(3):
                for c in groups:
                    c["remaining_capacity"] = max(
                        0, c["effective_workers"] - c["active"])
                ranked = placement.rank_candidates(groups, NOW + step)
                chosen = ranked[0]
                counts[chosen["server_id"]] += 1
                for c in groups:
                    if (c["server_id"] == chosen["server_id"]
                            and c["group_id"] == chosen["group_id"]):
                        c["active"] += 1
            return counts

        counts = run(["srv-a", "srv-b"])
        self.assertEqual(counts, {"srv-a": 2, "srv-b": 1})
        # 服务器 ID 互换不改变基于容量的结果（无 ID/IP 偏好分支）
        self.assertEqual(run(["srv-b", "srv-a"]),
                         {"srv-b": 2, "srv-a": 1})

    def test_rank_ignores_server_id_or_ip_for_ordering(self):
        a1 = _cand(server_id="zzz", group_id="grp-1")
        b1 = _cand(server_id="aaa", group_id="grp-2")
        out1 = [c["server_id"] for c in placement.rank_candidates([a1, b1], NOW)]
        a2 = _cand(server_id="aaa", group_id="grp-1")
        b2 = _cand(server_id="zzz", group_id="grp-2")
        out2 = [c["server_id"] for c in placement.rank_candidates([a2, b2], NOW)]
        # 相同指标、相同输入位置下，仅交换 ID 不改变选择顺序（不按 ID 排序）
        self.assertEqual(out1, ["zzz", "aaa"])
        self.assertEqual(out2, ["aaa", "zzz"])

    def test_more_than_three_candidates_use_power_of_two_choices(self):
        cands = [
            _cand(server_id="srv-a", group_id=f"grp-{i}",
                  active=0, queue=0, workers=1, capacity=1,
                  effective_workers=1, remaining_capacity=1)
            for i in range(5)
        ]
        # 同一 now 结果确定（纯函数），且全部合法候选都返回
        out_a = placement.rank_candidates(copy.deepcopy(cands), NOW)
        out_b = placement.rank_candidates(copy.deepcopy(cands), NOW)
        self.assertEqual([c["server_id"] for c in out_a],
                         [c["server_id"] for c in out_b])
        self.assertEqual(len(out_a), 5)
        # P2C 采样使任一候选在不同随机源下都有机会成为首个（非固定排序）
        tops = set()
        for seed in range(20):
            out = placement.rank_candidates(
                copy.deepcopy(cands), NOW, rng=random.Random(seed))
            self.assertEqual(len(out), 5)
            tops.add(out[0]["group_id"])
        self.assertGreater(len(tops), 1)
        # 无效候选仍在 P2C 前被过滤
        cands.append(_cand(server_id="bad", available=False))
        self.assertEqual(
            len(placement.rank_candidates(cands, NOW, rng=random.Random(1))),
            5)


if __name__ == "__main__":
    unittest.main()
