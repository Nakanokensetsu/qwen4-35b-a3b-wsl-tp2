"""8本同時の落ち込みの正体を見る: 各本の文字が届いた時刻を記録し、回ごとの合計速度・最長の停止・停止の起きた時刻を出す。"""
import json, os, threading, time, urllib.request, uuid
URL = os.environ.get("BENCH_URL", "http://127.0.0.1:8081"); MODEL = os.environ.get("BENCH_MODEL", "bonsai-27b")
SHORT = "日本の四季について、季節ごとの特徴と楽しみ方を詳しく説明してください。"

def one(prompt, out):
    b = {"model": MODEL, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 200,
         "temperature": 0.3, "messages": [{"role": "user", "content": prompt}],
         "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time(); ts = []; n = 0
    r = urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", json.dumps(b).encode(),
                               {"Content-Type": "application/json"}), timeout=900)
    for line in r:
        line = line.decode()
        if not line.startswith("data: ") or "[DONE]" in line: continue
        d = json.loads(line[6:])
        if d.get("choices") and d["choices"][0]["delta"].get("content"): ts.append(time.time())
        if d.get("usage"): n = d["usage"]["completion_tokens"]
    out.append((t0, ts, n))

for rep in range(int(os.environ.get("REPS", "12"))):
    nonce = uuid.uuid4().hex[:8]; res = []; ths = []; T0 = time.time()
    for i in range(8):
        th = threading.Thread(target=one, args=(SHORT + f" ({nonce}{i})", res)); th.start(); ths.append(th)
    for th in ths: th.join()
    W = time.time() - T0; tot = sum(r[2] for r in res)
    gaps = []
    for t0, ts, n in res:
        g = [(b - a, a - T0) for a, b in zip(ts, ts[1:])]
        gaps.extend(g)
    gaps.sort(reverse=True)
    ttft = max(ts[0] - t0 for t0, ts, n in res)
    big = [f"{d*1000:.0f}ms@{at:.2f}s" for d, at in gaps[:4]]
    print(f"#{rep:2d} 合計 {tot/W:6.1f} tok/s  所要 {W:5.2f}s  TTFT最大 {ttft:.2f}  長い停止 {' '.join(big)}", flush=True)
