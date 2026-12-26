"""0.39.83 Task 2：统一模型 enabled 与有效不可变组形状的纯函数测试。

覆盖：
- IMG 旧 domain.model_enabled 读取、OCR/PA 行 enabled 缺省 false、
  TTS/ASR 旧行按正 worker 迁移；域/模型禁用、worker=0、未配置模型不自动启用；
- cards=1 每张正 worker 卡独立单组；cards=N 从同机可用配置卡选 N 张；
  cards 来自模型配置而非服务器 GPU 数，缺 N 卡不授予半组；
- 相同成员卡生成稳定合法 group_id，不同域/模型/卡集不冲突；
- workers_map 与 capacity 不被压成固定 1，多卡组容量不简单翻倍。
"""
import copy
import re
import unittest

import placement
import llm_schema


GROUP_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _server(domains=None, enabled=True, drain=False, sid="srv-a"):
    return {"id": sid, "enabled": enabled, "drain": drain,
            "domains": domains or {}}


def _domain(models=None, enabled=True, **extra):
    d = {"enabled": enabled, "models": models or {}}
    d.update(extra)
    return d


class EffectiveModelsTests(unittest.TestCase):
    def test_img_legacy_model_enabled_read_and_unconfigured_not_enabled(self):
        models = {
            "qwen": {"gpus": [0, 1], "workers": 1, "cards": 2,
                     "concurrency": 1},
            "zimage": {"gpus": [2], "workers": 1, "cards": 1,
                       "concurrency": 1},
        }
        srv = _server({"IMG": _domain(
            models, model_enabled={"qwen": False, "moss": True})})
        eff = {m["model"]: m for m in placement.effective_models(srv, "IMG")}
        self.assertEqual(set(eff), {"qwen", "zimage"})
        self.assertIs(eff["qwen"]["enabled"], False)
        # 未配置的 moss 即使 model_enabled=True 也不得出现/自动启用
        self.assertNotIn("moss", eff)
        # 旧 IMG 配置行缺 enabled 且 model_enabled 未提及：保留旧语义启用
        self.assertIs(eff["zimage"]["enabled"], True)

    def test_img_explicit_row_enabled_overrides_legacy_map(self):
        srv = _server({"IMG": _domain({
            "qwen": {"enabled": True, "gpus": [0], "workers": 1},
            "zimage": {"enabled": False, "gpus": [1], "workers": 1}},
            model_enabled={"qwen": False, "zimage": True})})
        eff = {m["model"]: m
               for m in placement.effective_models(srv, "IMG")}
        self.assertIs(eff["qwen"]["enabled"], True)
        self.assertIs(eff["zimage"]["enabled"], False)

    def test_ocr_paddleocr_row_enabled_defaults_false(self):
        srv = _server({
            "OCR": _domain({
                "mineru": {"gpus": [0], "workers": 1, "cards": 1,
                           "concurrency": 1}}),
            "PADDLEOCR": _domain({
                "vl": {"enabled": True, "gpus": [1], "workers": 2,
                       "cards": 1, "concurrency": 2},
                "v6": {"gpus": [2], "workers": 1, "cards": 1,
                       "concurrency": 1}}),
        })
        ocr = {m["model"]: m for m in placement.effective_models(srv, "OCR")}
        pa = {m["model"]: m
              for m in placement.effective_models(srv, "PADDLEOCR")}
        self.assertIs(ocr["mineru"]["enabled"], False)
        self.assertIs(pa["vl"]["enabled"], True)
        self.assertIs(pa["v6"]["enabled"], False)

    def test_tts_asr_legacy_rows_migrate_by_positive_worker(self):
        srv = _server({
            "TTS": _domain({
                "qwen3-tts": {"gpus": [0], "workers": 1, "cards": 1,
                              "concurrency": 1},
                "cosyvoice3": {"gpus": [], "workers": 0, "cards": 1,
                               "concurrency": 0},
                "indextts2": {"gpus": [1], "workers": 0, "cards": 1,
                              "concurrency": 0,
                              "workers_map": {"1": 0}},
                "moss-vg": {"enabled": False, "gpus": [1], "workers": 2,
                            "cards": 1, "concurrency": 2},
            }),
            "ASR": _domain({
                "paraformer-zh": {"gpus": [0], "workers": 2,
                                  "card": 1, "cards": 1,
                                  "concurrency": 2},
                "sensevoice-small": {"gpus": [1], "workers": 1,
                                     "cards": 1, "concurrency": 1,
                                     "workers_map": {"1": 3}},
                "whisper-large-v3-turbo": {"gpus": [], "workers": 0,
                                           "cards": 1, "concurrency": 0},
            }),
        })
        tts = {m["model"]: m for m in placement.effective_models(srv, "TTS")}
        asr = {m["model"]: m for m in placement.effective_models(srv, "ASR")}
        self.assertIs(tts["qwen3-tts"]["enabled"], True)
        self.assertIs(tts["cosyvoice3"]["enabled"], False)
        self.assertIs(tts["indextts2"]["enabled"], False)
        self.assertIs(tts["moss-vg"]["enabled"], False)
        self.assertIs(asr["paraformer-zh"]["enabled"], True)
        self.assertIs(asr["sensevoice-small"]["enabled"], True)
        self.assertIs(asr["whisper-large-v3-turbo"]["enabled"], False)

    def test_enabled_worker_zero_and_domain_model_disable_are_separate(self):
        srv = _server({
            "IMG": _domain({
                "qwen": {"enabled": True, "gpus": [0], "workers": 0,
                         "cards": 1, "concurrency": 0},
                "zimage": {"enabled": False, "gpus": [1], "workers": 1,
                           "cards": 1, "concurrency": 1},
            }, enabled=False),
        })
        eff = {m["model"]: m
               for m in placement.effective_models(srv, "IMG")}
        # 模型 enabled 与域 enabled / worker=0 分离
        self.assertIs(eff["qwen"]["enabled"], True)
        self.assertIs(eff["zimage"]["enabled"], False)
        # 域禁用：即便模型 enabled 也没有候选组
        self.assertEqual(
            placement.group_candidates(srv, "IMG", "qwen", [0, 1]), [])
        # 模型禁用：有空闲卡也不给组
        self.assertEqual(
            placement.group_candidates(srv, "IMG", "zimage", [0, 1]), [])
        # 模型启用但 worker=0：有卡也不给组
        srv["domains"]["IMG"]["enabled"] = True
        self.assertEqual(
            placement.group_candidates(srv, "IMG", "qwen", [0, 1]), [])

    def test_unconfigured_model_and_disabled_server_have_no_groups(self):
        srv = _server({"IMG": _domain({
            "qwen": {"enabled": True, "gpus": [0], "workers": 1,
                     "cards": 1, "concurrency": 1}})})
        self.assertEqual(placement.effective_models(srv, "TTS"), [])
        self.assertEqual(
            placement.group_candidates(srv, "IMG", "zimage", [0]), [])
        self.assertEqual(
            placement.group_candidates(_server(srv["domains"], enabled=False),
                                       "IMG", "qwen", [0]), [])
        self.assertEqual(
            placement.group_candidates(_server(srv["domains"], drain=True),
                                       "IMG", "qwen", [0]), [])


class GroupShapeTests(unittest.TestCase):
    def _model_server(self, model_cfg, domain="IMG", model="qwen",
                      gpus_cached=None):
        srv = _server({domain: _domain({model: model_cfg})})
        srv["gpus_cached"] = list(gpus_cached or [])
        srv["reserved_gpus"] = []
        return srv

    def test_cards_one_creates_one_group_per_positive_worker_gpu(self):
        cfg = {"enabled": True, "gpus": [0, 1, 2], "workers": 1,
               "workers_map": {"0": 3, "1": 2, "2": 1}, "cards": 1,
               "concurrency": 6}
        srv = self._model_server(cfg)
        groups = placement.group_candidates(srv, "IMG", "qwen", [0, 1, 2])
        self.assertEqual([g["gpus"] for g in groups], [[0], [1], [2]])
        self.assertEqual([g["workers"] for g in groups], [3, 2, 1])
        self.assertEqual([g["capacity"] for g in groups], [3, 2, 1])
        self.assertTrue(all(g["cards"] == 1 for g in groups))
        self.assertTrue(all(isinstance(g["mem"], int) for g in groups))
        for group in groups:
            self.assertEqual(
                set(group),
                {"group_id", "gpus", "workers", "cards", "mem", "capacity",
                 "workers_map", "lease_shape"})
            self.assertRegex(group["group_id"], GROUP_ID_RE)
            self.assertEqual(
                group["lease_shape"],
                placement.lease_shape_for_gpus(group["gpus"]))
        self.assertEqual([g["workers_map"] for g in groups],
                         [{"0": 3}, {"1": 2}, {"2": 1}])

    def test_free_gpus_and_zero_worker_cards_are_excluded(self):
        cfg = {"enabled": True, "gpus": [0, 1, 2], "workers": 2,
               "workers_map": {"0": 0, "1": 2, "2": 4}, "cards": 1,
               "concurrency": 6}
        srv = self._model_server(cfg)
        groups = placement.group_candidates(srv, "IMG", "qwen", [1, 2])
        self.assertEqual([g["gpus"] for g in groups], [[1], [2]])
        self.assertEqual([g["workers"] for g in groups], [2, 4])
        self.assertEqual([g["capacity"] for g in groups], [2, 4])
        # 全部卡都有配置但 worker=0：不给组
        zero = dict(cfg, workers=0, workers_map={"0": 0, "1": 0, "2": 0})
        self.assertEqual(
            placement.group_candidates(
                self._model_server(zero), "IMG", "qwen", [0, 1, 2]), [])

    def test_cards_n_selects_n_free_configured_cards_no_half_group(self):
        cfg = {"enabled": True, "gpus": [0, 1, 2], "workers": 1,
               "workers_map": {"0": 3, "1": 2, "2": 1}, "cards": 2,
               "concurrency": 2}
        srv = self._model_server(cfg)
        groups = placement.group_candidates(srv, "IMG", "qwen", [0, 1, 2])
        self.assertEqual(
            [g["gpus"] for g in groups], [[0, 1], [0, 2], [1, 2]])
        for group in groups:
            self.assertEqual(group["cards"], 2)
            self.assertEqual(group["capacity"], 2)
        by = {tuple(g["gpus"]): g for g in groups}
        self.assertEqual(by[(0, 1)]["workers"], 5)
        self.assertEqual(by[(0, 2)]["workers"], 4)
        self.assertEqual(by[(1, 2)]["workers"], 3)
        # 任意满足 N 的同机空闲组合可用，而非固定静态分组
        only = placement.group_candidates(srv, "IMG", "qwen", [0, 2])
        self.assertEqual([g["gpus"] for g in only], [[0, 2]])
        # 缺一张卡不得授予半组、不得缩容为单卡
        self.assertEqual(
            placement.group_candidates(srv, "IMG", "qwen", [1]), [])
        self.assertEqual(
            placement.group_candidates(srv, "IMG", "qwen", []), [])
        # 缺 N 张配置卡也无组
        few = dict(cfg, gpus=[0], workers_map={"0": 3})
        self.assertEqual(
            placement.group_candidates(
                self._model_server(few), "IMG", "qwen", [0, 1]), [])

    def test_cards_not_equal_to_server_gpu_count(self):
        cfg = {"enabled": True, "gpus": [0, 1], "workers": 1,
               "workers_map": {"0": 2, "1": 2}, "cards": 2,
               "concurrency": 1}
        srv = self._model_server(cfg, gpus_cached=list(range(8)))
        groups = placement.group_candidates(
            srv, "IMG", "qwen", list(range(8)))
        self.assertEqual([g["gpus"] for g in groups], [[0, 1]])
        self.assertEqual(groups[0]["cards"], 2)
        # 服务器 GPU 多也不得按服务器总数扩卡/拼卡
        single = dict(cfg, cards=1, gpus=[0, 1],
                      workers_map={"0": 2, "1": 2})
        groups = placement.group_candidates(
            self._model_server(single, gpus_cached=list(range(8))),
            "IMG", "qwen", list(range(8)))
        self.assertEqual(sorted(g["gpus"][0] for g in groups), [0, 1])
        self.assertTrue(all(g["cards"] == 1 for g in groups))

    def test_group_id_stable_valid_and_unique_across_domain_model_cards(self):
        cfg = {"enabled": True, "gpus": [0, 1], "workers": 1,
               "workers_map": {"0": 2, "1": 2}, "cards": 1,
               "concurrency": 2}
        srv = self._model_server(cfg)
        first = placement.group_candidates(srv, "IMG", "qwen", [0, 1])
        second = placement.group_candidates(srv, "IMG", "qwen", [1, 0])
        self.assertEqual([g["group_id"] for g in first],
                         [g["group_id"] for g in second])
        # 配置形状变化但成员卡相同 -> group_id 稳定
        cfg2 = dict(cfg, workers=3, workers_map={"0": 3, "1": 1},
                    concurrency=4)
        third = placement.group_candidates(
            self._model_server(cfg2), "IMG", "qwen", [0, 1])
        self.assertEqual([g["group_id"] for g in first],
                         [g["group_id"] for g in third])
        ids = {g["group_id"] for g in first}
        # 同域同卡集不同模型得到相同域级 group_id（租约不绑定模型）
        gs_model = placement.group_candidates(
            self._model_server(cfg, model="zimage"), "IMG", "zimage", [0, 1])
        self.assertEqual([g["group_id"] for g in gs_model],
                         [g["group_id"] for g in first])
        ids.update(g["group_id"] for g in gs_model)
        # 不同域/卡集不冲突
        for domain in ("TTS", "OCR", "PADDLEOCR"):
            gs = placement.group_candidates(
                self._model_server(cfg, domain=domain), domain, "qwen",
                [0, 1])
            ids.update(g["group_id"] for g in gs)
        self.assertEqual(len(ids), 2 + 3 * 2)
        # 卡集不同也不冲突
        cfg_pair = dict(cfg, cards=2)
        pair = placement.group_candidates(
            self._model_server(cfg_pair), "IMG", "qwen", [0, 1])
        self.assertNotEqual(pair[0]["group_id"], first[0]["group_id"])
        for gid in [g["group_id"] for g in pair]:
            self.assertRegex(gid, GROUP_ID_RE)
        # 超长名称也生成合法 1~64 位 id
        long_model = "m" * 100
        long_srv = self._model_server(cfg, model=long_model)
        long_gs = placement.group_candidates(
            long_srv, "IMG", long_model, [0])
        self.assertEqual(len(long_gs), 1)
        self.assertRegex(long_gs[0]["group_id"], GROUP_ID_RE)
        # make_group_id 只接受 domain+gpus，同一卡集不同模型相同
        self.assertEqual(placement.make_group_id("IMG", [1, 0]),
                         placement.make_group_id("img", [0, 1]))

    def test_workers_map_and_capacity_not_flattened_to_one(self):
        cfg = {"enabled": True, "gpus": [0], "workers": 2,
               "workers_map": {"0": 5}, "cards": 1, "concurrency": 5}
        srv = self._model_server(cfg)
        g = placement.group_candidates(srv, "IMG", "qwen", [0])[0]
        self.assertEqual(g["workers"], 5)
        self.assertEqual(g["capacity"], 5)
        # 多卡无显式 concurrency：按总 worker 配额 / 卡数，不翻倍
        cfg2 = {"enabled": True, "gpus": [0, 1], "workers": 2,
                "workers_map": {"0": 4, "1": 2}, "cards": 2,
                "concurrency": 0}
        g2 = placement.group_candidates(
            self._model_server(cfg2), "IMG", "qwen", [0, 1])[0]
        self.assertEqual(g2["workers"], 6)
        self.assertEqual(g2["capacity"], 3)
        # 显式并发配额按组生效
        cfg3 = dict(cfg2, concurrency=2)
        g3 = placement.group_candidates(
            self._model_server(cfg3), "IMG", "qwen", [0, 1])[0]
        self.assertEqual(g3["workers"], 6)
        self.assertEqual(g3["capacity"], 2)

    def test_mem_from_config_is_exposed_per_group(self):
        cfg = {"enabled": True, "gpus": [0, 1], "workers": 2,
               "workers_map": {"0": 2, "1": 2}, "cards": 1,
               "concurrency": 2, "mem": 12000}
        srv = self._model_server(cfg)
        groups = placement.group_candidates(srv, "IMG", "qwen", [0, 1])
        self.assertEqual([g["mem"] for g in groups], [12000, 12000])
        # 原始配置对象不得被修改
        before = copy.deepcopy(srv)
        placement.effective_models(srv, "IMG")
        placement.group_candidates(srv, "IMG", "qwen", [0, 1])
        self.assertEqual(srv, before)


    def test_partial_workers_map_missing_gpu_is_zero_authoritative(self):
        # C2：workers_map 非空时每卡权威，缺 key 的配置卡=0，不回退 workers
        for domain, model in (("TTS", "qwen3-tts"),
                              ("ASR", "paraformer-zh")):
            cfg = {"enabled": True, "gpus": [0, 1], "workers": 2,
                   "workers_map": {"0": 2}, "cards": 1, "concurrency": 2}
            srv = self._model_server(cfg, domain=domain, model=model)
            eff = placement.effective_models(srv, domain)[0]
            self.assertEqual(eff["gpus"], [0, 1])
            self.assertEqual(eff["workers_map"], {"0": 2})
            groups = placement.group_candidates(
                srv, domain, model, [0, 1])
            self.assertEqual([g["gpus"] for g in groups], [[0]])
            self.assertEqual(groups[0]["workers"], 2)
            self.assertEqual(groups[0]["capacity"], 2)
            self.assertEqual(groups[0]["workers_map"], {"0": 2})
        # 非空 map 全 0 时 workers 也不得回填正容量
        cfg0 = {"enabled": True, "gpus": [0, 1], "workers": 2,
                "workers_map": {"0": 0}, "cards": 1, "concurrency": 2}
        srv0 = self._model_server(cfg0, domain="TTS", model="qwen3-tts")
        self.assertEqual(
            placement.group_candidates(srv0, "TTS", "qwen3-tts", [0, 1]), [])

    def test_reserved_gpus_excluded_even_when_free_gpus_none(self):
        # C3：server.reserved_gpus 在函数内部必须排除
        cfg = {"enabled": True, "gpus": [0, 1], "workers": 1,
               "workers_map": {"0": 1, "1": 1}, "cards": 1,
               "concurrency": 2}
        srv = self._model_server(cfg)
        srv["reserved_gpus"] = [1]
        groups = placement.group_candidates(srv, "IMG", "qwen", None)
        self.assertEqual([g["gpus"] for g in groups], [[0]])
        groups = placement.group_candidates(srv, "IMG", "qwen", [0, 1])
        self.assertEqual([g["gpus"] for g in groups], [[0]])
        cfg2 = dict(cfg, cards=2, concurrency=1)
        srv2 = self._model_server(cfg2)
        srv2["reserved_gpus"] = [1]
        self.assertEqual(
            placement.group_candidates(srv2, "IMG", "qwen", [0, 1]), [])
        self.assertEqual(
            placement.group_candidates(srv2, "IMG", "qwen", None), [])

    def test_old_flat_with_enabled_still_recognizes_numeric_gpus(self):
        srv = _server({"TTS": _domain({"cosyvoice3": {
            "0": 2, "enabled": True}})})
        eff = placement.effective_models(srv, "TTS")
        self.assertEqual(len(eff), 1)
        self.assertEqual(eff[0]["gpus"], [0])
        self.assertIs(eff[0]["enabled"], True)
        self.assertEqual(eff[0]["workers_map"], {"0": 2})
        groups = placement.group_candidates(srv, "TTS", "cosyvoice3", [0])
        self.assertEqual([g["gpus"] for g in groups], [[0]])
        self.assertEqual(groups[0]["workers"], 2)
        self.assertEqual(groups[0]["capacity"], 2)
        # enabled 缺省 false 的旧扁平也能正 worker 迁移
        srv2 = _server({"TTS": _domain({"cosyvoice3": {"0": 1}})})
        eff2 = placement.effective_models(srv2, "TTS")[0]
        self.assertEqual(eff2["gpus"], [0])
        self.assertIs(eff2["enabled"], True)

    def test_capacity_never_exceeds_group_total_workers(self):
        cfg = {"enabled": True, "gpus": [0, 1], "workers": 2,
               "workers_map": {"0": 2, "1": 1}, "cards": 2,
               "concurrency": 99}
        srv = self._model_server(cfg)
        group = placement.group_candidates(srv, "IMG", "qwen", [0, 1])[0]
        self.assertEqual(group["workers"], 3)
        self.assertEqual(group["capacity"], 3)
        self.assertEqual(group["workers_map"], {"0": 2, "1": 1})
        cfg0 = dict(cfg, concurrency=1)
        g0 = placement.group_candidates(
            self._model_server(cfg0), "IMG", "qwen", [0, 1])[0]
        self.assertEqual(g0["capacity"], 1)

    def test_group_id_normalizes_domain_case(self):
        cfg = {"enabled": True, "gpus": [0], "workers": 1,
               "workers_map": {"0": 1}, "cards": 1, "concurrency": 1}
        srv = self._model_server(cfg)
        upper = placement.group_candidates(srv, "IMG", "qwen", [0])
        lower = placement.group_candidates(srv, "img", "qwen", [0])
        self.assertEqual([g["group_id"] for g in upper],
                         [g["group_id"] for g in lower])
        self.assertEqual(
            placement.make_group_id("IMG", [0]),
            placement.make_group_id("img", [0]))
        # lease_shape_for_gpus canonical 形状与非法输入
        shape = placement.lease_shape_for_gpus([1, 0])
        self.assertEqual(shape, {
            "gpus": [0, 1], "workers": 2, "mem_budget_mb": 0,
            "cards": 2, "capacity": 2, "workers_map": {"0": 1, "1": 1},
        })
        for bad in (None, [], [-1], [True], [0, 0], "0", 0):
            self.assertIsNone(placement.lease_shape_for_gpus(bad))

    def test_same_domain_models_share_gid_and_canonical_lease_shape(self):
        srv = _server({"IMG": _domain({
            "qwen": {"enabled": True, "gpus": [0, 1], "workers": 2,
                     "workers_map": {"0": 2, "1": 1}, "cards": 2,
                     "concurrency": 1},
            "zimage": {"enabled": True, "gpus": [0, 1], "workers": 2,
                       "workers_map": {"0": 1, "1": 1}, "cards": 2,
                       "concurrency": 2, "mem": 2048},
        })})
        gq = placement.group_candidates(srv, "IMG", "qwen", [0, 1])
        gz = placement.group_candidates(srv, "IMG", "zimage", [0, 1])
        self.assertEqual(len(gq), 1)
        self.assertEqual(len(gz), 1)
        self.assertEqual(gq[0]["group_id"], gz[0]["group_id"])
        self.assertEqual(gq[0]["group_id"],
                         placement.make_group_id("IMG", [0, 1]))
        # 模型 profile 不同但域级 canonical lease shape 相同
        self.assertEqual(gq[0]["workers"], 3)
        self.assertEqual(gz[0]["workers"], 2)
        self.assertEqual(gq[0]["mem"], 0)
        self.assertEqual(gz[0]["mem"], 2048)
        canonical = placement.lease_shape_for_gpus([0, 1])
        self.assertEqual(gq[0]["lease_shape"], canonical)
        self.assertEqual(gz[0]["lease_shape"], canonical)

    def test_extreme_old_empty_gpu_positive_workers_enabled_true(self):
        # Minor2：极旧 TTS/ASR 行 {gpus: [], workers: 2} 正 worker 迁移 true
        for domain, model in (("TTS", "qwen3-tts"),
                              ("ASR", "paraformer-zh")):
            srv = _server({domain: _domain({model: {
                "gpus": [], "workers": 2, "cards": 1, "concurrency": 2}})})
            eff = placement.effective_models(srv, domain)[0]
            self.assertIs(eff["enabled"], True)
            self.assertEqual(eff["workers"], 2)
            self.assertEqual(
                placement.group_candidates(srv, domain, model, None), [])

    def test_llm_group_worker_one_capacity_concurrency_cards_group(self):
        # LLM：每卡组 worker 数固定 1（整组加载 1 个模型实例）；卡数=卡组
        # GPU 张数；并发数=max num 作为组容量/work 数。
        row = llm_schema.clean_row("m1", {
            "enabled": True, "unit": "llm.service", "kind": "vllm",
            "gpus": [0, 1], "port": 8001, "concurrency": 8}, [0, 1, 2])
        srv = _server({"LLM": _domain({"m1": row})})
        eff = placement.effective_models(srv, "LLM")[0]
        self.assertEqual(eff["cards"], 2)
        self.assertEqual(eff["workers"], 1)
        self.assertEqual(eff["concurrency"], 8)
        groups = placement.group_candidates(srv, "LLM", "m1", [0, 1, 2])
        self.assertEqual(len(groups), 1)
        g = groups[0]
        self.assertEqual(g["gpus"], [0, 1])
        self.assertEqual(g["cards"], 2)
        self.assertEqual(g["workers"], 1)
        self.assertEqual(g["capacity"], 8)
        self.assertEqual(g["workers_map"], {"0": 1, "1": 0})
        self.assertEqual(g["lease_shape"],
                         placement.lease_shape_for_gpus([0, 1]))
        # 卡组 2 张卡缺任一张都不授予半组
        self.assertEqual(
            placement.group_candidates(srv, "LLM", "m1", [0]), [])
        self.assertEqual(
            placement.group_candidates(srv, "LLM", "m1", [1]), [])
        # 旧行（旧 workers=4/map 每卡 4）仍按新 LLM 语义产出；畸形 cards!=卡组
        # 张数被拒绝，不产生半组
        old_srv = _server({"LLM": _domain({"m1": {
            "enabled": True, "gpus": [0, 1], "workers": 4,
            "workers_map": {"0": 4, "1": 4}, "cards": 2,
            "concurrency": 8}})})
        og = placement.group_candidates(old_srv, "LLM", "m1", [0, 1])[0]
        self.assertEqual(og["workers"], 1)
        self.assertEqual(og["capacity"], 8)
        self.assertEqual(og["workers_map"], {"0": 1, "1": 0})
        bad_srv = _server({"LLM": _domain({"m1": {
            "enabled": True, "gpus": [0, 1], "workers": 1,
            "workers_map": {"0": 1, "1": 0}, "cards": 1,
            "concurrency": 8}})})
        self.assertEqual(
            placement.group_candidates(bad_srv, "LLM", "m1", [0, 1]), [])

if __name__ == "__main__":
    unittest.main()
