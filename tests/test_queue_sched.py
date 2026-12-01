#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""queue_sched 单元测试（不依赖 GPU / FastAPI）。"""
import time

import pytest

from queue_sched import QueueFull, QueueTimeout, Scheduler


def _wait_event(t, timeout=2.0):
    assert t._event.wait(timeout), "ticket 未被放行"


def _make(hot="A", conc=None, debounce=0.0, timeout=10.0, limit=500):
    hot_box = {"value": hot}

    def hot_fn():
        return hot_box["value"]

    def conc_fn(target):
        if conc is None:
            return 1
        return conc.get(target, 1)

    s = Scheduler(
        limit_fn=lambda: limit,
        timeout_fn=lambda: timeout,
        debounce_fn=lambda: debounce,
        hot_fn=hot_fn,
        concurrency_fn=conc_fn,
    )
    return s, hot_box


def _submit(s, target, weight=1):
    return s.submit(target, weight)


def test_loaded_model_can_jump_queue():
    s, _ = _make(hot="A", debounce=0.3)
    try:
        b = _submit(s, "B")
        a = _submit(s, "A")
        _wait_event(a)
        assert a.state == "admitted"
        assert b.state == "waiting"
        a.release()
        # A 空后，B 才可能被选中
        _wait_event(b)
        assert b.state == "admitted"
        b.release()
    finally:
        s.stop()


def test_debounce_cancelled_by_loaded_request():
    s, _ = _make(hot="A", debounce=0.3)
    try:
        b = _submit(s, "B")
        a = _submit(s, "A")
        _wait_event(a)
        assert a.state == "admitted"
        assert b.state == "waiting"
        a.release()
    finally:
        s.stop()


def test_most_waiting_target_selected_after_idle():
    s, _ = _make(hot="A", debounce=0.05)
    try:
        b1 = _submit(s, "B")
        c1 = _submit(s, "C")
        c2 = _submit(s, "C")
        _wait_event(c1)
        assert c1.state == "admitted"
        assert b1.state == "waiting"
        assert c2.state == "waiting"
        c1.release()
        _wait_event(c2)
        assert c2.state == "admitted"
        c2.release()
        _wait_event(b1)
        assert b1.state == "admitted"
        b1.release()
    finally:
        s.stop()


def test_no_aging_loaded_target_starves_others():
    s, _ = _make(hot="A", debounce=0.05)
    try:
        a1 = _submit(s, "A")
        _wait_event(a1)
        b1 = _submit(s, "B")
        a2 = _submit(s, "A")
        time.sleep(0.05)
        assert a2.state == "waiting"      # A 已占满并发 1
        a1.release()
        _wait_event(a2)                   # A 释放后优先给 A
        assert a2.state == "admitted"
        assert b1.state == "waiting"
        a2.release()
        a3 = _submit(s, "A")
        _wait_event(a3)
        assert a3.state == "admitted"
        assert b1.state == "waiting"
        a3.release()
        _wait_event(b1)
        assert b1.state == "admitted"
        b1.release()
    finally:
        s.stop()


def test_timeout_returns_504_signal():
    s, _ = _make(hot="A", timeout=0.05)
    try:
        a = _submit(s, "A")
        _wait_event(a)
        b = _submit(s, "B")
        with pytest.raises(QueueTimeout) as ei:
            b.wait()
        assert ei.value.target == "B"
        assert ei.value.waited_s >= 0.04
        a.release()
    finally:
        s.stop()


def test_queue_limit_returns_full():
    s, _ = _make(hot="A", limit=1)
    try:
        a = _submit(s, "A")
        _wait_event(a)
        b = _submit(s, "B")     # 唯一等待名额
        with pytest.raises(QueueFull) as ei:
            _submit(s, "C")
        assert ei.value.limit == 1
        a.release()
        _wait_event(b)
        b.release()
    finally:
        s.stop()


def test_tts_weight_two_blocks_single_until_release():
    s, _ = _make(hot="tts", conc={"tts": 2})
    try:
        batch = _submit(s, "tts", weight=2)
        _wait_event(batch)
        assert batch.state == "admitted"
        single = _submit(s, "tts", weight=1)
        time.sleep(0.05)
        assert single.state == "waiting"
        batch.release()
        _wait_event(single)
        assert single.state == "admitted"
        single.release()
    finally:
        s.stop()


def test_position_counts_same_target_ahead():
    s, _ = _make(hot="A")
    try:
        a = _submit(s, "A")
        _wait_event(a)
        b1 = _submit(s, "B")
        b2 = _submit(s, "B")
        assert b1.position() == 0
        assert b2.position() == 1
        a.release()
        b1.release()
        b2.release()
    finally:
        s.stop()


def test_snapshot_reports_waiting_and_active():
    s, _ = _make(hot="A")
    try:
        a = _submit(s, "A")
        _wait_event(a)
        b = _submit(s, "B")
        snap = s.snapshot()
        assert snap["current"] == "A"
        assert snap["targets"]["A"]["active"] == 1
        assert snap["targets"]["B"]["waiting"] == 1
        a.release()
        b.release()
    finally:
        s.stop()
