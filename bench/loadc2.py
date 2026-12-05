import sys,time,threading,uuid,json,urllib.request,statistics as st
import load
from mon import Mon
def chat(prompt,max_tokens,out,key):
    b={"model":load.MODEL,"stream":True,"stream_options":{"include_usage":True},"max_tokens":max_tokens,"temperature":0.3,
       "messages":[{"role":"user","content":prompt}],"chat_template_kwargs":{"enable_thinking":False}}
    t0=time.time();first=None;n=0;last=None;gap=0
    r=urllib.request.urlopen(urllib.request.Request(load.URL+"/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=900)
    for line in r:
        line=line.decode()
        if not line.startswith("data: ") or "[DONE]" in line: continue
        d=json.loads(line[6:])
        if d.get("choices") and d["choices"][0]["delta"].get("content"):
            now=time.time()
            if first is None: first=now-t0
            if last is not None: gap=max(gap,now-last)
            last=now
        if d.get("usage"): n=d["usage"]["completion_tokens"]
    out[key]=(first,time.time()-t0,n,gap)
tag=sys.argv[1]; R=[]
for i in range(int(sys.argv[2]) if len(sys.argv)>2 else 3):
    nonce=uuid.uuid4().hex[:12]; out={}; ths=[]; mon=Mon()
    jobs=[('L',f"識別子{nonce}\n"+load.longprompt(6),16)]+[(f'S{i}',load.SHORT+f" ({nonce}{i})",200) for i in range(4)]
    for k,p,m in jobs:
        th=threading.Thread(target=chat,args=(p,m,out,k));th.start();ths.append(th);time.sleep(0.05)
    for th in ths: th.join()
    mx=mon.end(); L=out['L'][0]; S=[out[f'S{j}'] for j in range(4)]
    sp=st.mean(s[2]/(s[1]-s[0]) for s in S); sttft=max(s[0] for s in S); mg=max(s[3] for s in S)
    R.append((L,sp,sttft,mg)); print(f"{tag}#{i} 長文の最初の文字まで {L:.2f}秒  短文の速さ {sp:.1f} tok/s/本  短文の最初の文字まで(最大) {sttft:.2f}秒  短文の途中の最長停止 {mg:.2f}秒{'  ※混入(最大'+str(mx)+'本)' if mx>5 else ''}",flush=True)
    time.sleep(2)
print(f"{tag} 平均: 長文 {st.mean(r[0] for r in R):.2f}秒 / 短文 {st.mean(r[1] for r in R):.1f} tok/s / 短文TTFT {st.mean(r[2] for r in R):.2f}秒 / 途中の最長停止 {max(r[3] for r in R):.2f}秒")
