import sys,time,threading,uuid
import load
from mon import Mon
def run(n,tag,reps=3):
    for r in range(reps):
        nonce=uuid.uuid4().hex[:8]; res=[]; ths=[]; m=Mon(); t0=time.time()
        for i in range(n):
            th=threading.Thread(target=load.chat,args=(load.SHORT+f" ({nonce}{i})",200,res)); th.start(); ths.append(th)
        for th in ths: th.join()
        mx=m.end(); w=time.time()-t0; tot=sum(x[2] for x in res)
        dec=[x[2]/(x[1]-x[0]) for x in res]
        print(f"{tag}#{r} 合計 {tot/w:.1f} tok/s  1本あたり {sum(dec)/len(dec):.1f} tok/s  TTFT最大 {max(x[0] for x in res):.2f}{'  ※混入(最大'+str(mx)+'本)' if mx>n else ''}",flush=True)
        time.sleep(1)
run(1,'単独'); run(8,'8本同時'); run(16,'16本同時',2)
