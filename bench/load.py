#!/usr/bin/env python3
"""停止枠でのステップ内訳プロファイル用の負荷発生器。
vLLM を --profiler-config 付きで起動した状態で、シナリオごとに /start_profile → 負荷 → /stop_profile を行う。
使い方: python3 load.py [A|B|C|ALL]   (A=単独decode, B=8本同時decode, C=長文prefill+4本decode)"""
import json, sys, time, threading, urllib.request
import os
URL = os.environ.get("BENCH_URL", "http://127.0.0.1:8181")
MODEL = os.environ.get("BENCH_MODEL", "qwen4")

def post(path, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else b""
    req = urllib.request.Request(URL + path, data, {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout).read()

def chat(prompt, max_tokens, out):
    b = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True},
         "max_tokens": max_tokens, "temperature": 0.3,
         "messages": [{"role": "user", "content": prompt}],
         "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time(); first = None; n = 0
    r = urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(),
                               {"Content-Type": "application/json"}), timeout=900)
    for line in r:
        line = line.decode()
        if not line.startswith("data: ") or "[DONE]" in line: continue
        d = json.loads(line[6:])
        if d.get("choices") and d["choices"][0]["delta"].get("content"):
            if first is None: first = time.time() - t0
        if d.get("usage"): n = d["usage"]["completion_tokens"]
    out.append((first, time.time() - t0, n))

SHORT = "日本の四季について、季節ごとの特徴と楽しみ方を詳しく説明してください。"
def longprompt(k):  # 約k千トークンの長文(ほぼ重複しない)
    base = "港湾工事における潜水作業の安全管理では、作業前点検、合図の確認、減圧表の遵守が重要である。"
    return "".join(f"[{i}] {base}" for i in range(k * 55)) + "\n上の文章を3行で要約してください。"

def run(name, jobs):
    print(f"== シナリオ {name} ==", flush=True)
    post("/start_profile"); time.sleep(0.5)
    res = []; ths = []
    t0 = time.time()
    for p, m in jobs:
        th = threading.Thread(target=chat, args=(p, m, res)); th.start(); ths.append(th)
    for th in ths: th.join()
    wall = time.time() - t0
    post("/stop_profile")
    tot = sum(r[2] for r in res)
    print(f"  壁時間 {wall:.1f}s  生成 {tot} tok  合計 {tot/wall:.1f} tok/s  1本あたり {tot/wall/len(res):.1f} tok/s  TTFT {[round(r[0] or 0,2) for r in res]}", flush=True)
    time.sleep(3)  # トレース書き出し待ち

if __name__ == "__main__":
    which = (sys.argv[1] if len(sys.argv) > 1 else "ALL").upper()
    if which in ("A", "ALL"): run("A 単独decode(128tok)", [(SHORT, 128)])
    if which in ("B", "ALL"): run("B 8本同時decode(128tok)", [(SHORT + f" ({i})", 128) for i in range(8)])
    if which in ("C", "ALL"): run("C 長文prefill(約6K)+4本decode", [(longprompt(6), 16)] + [(SHORT + f" ({i})", 200) for i in range(4)])
