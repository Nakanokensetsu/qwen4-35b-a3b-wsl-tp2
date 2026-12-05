import threading,time,urllib.request
class Mon:
    def __init__(s): s.mx=0; s.stop=False; s.t=threading.Thread(target=s.run,daemon=True); s.t.start()
    def run(s):
        while not s.stop:
            try:
                for l in urllib.request.urlopen(''+__import__('load').URL+'/metrics',timeout=2).read().decode().splitlines():
                    if l.startswith('vllm:num_requests_running') or l.startswith('vllm:num_requests_waiting{'):
                        pass
                    if l.startswith('vllm:num_requests_running'): r=float(l.split()[-1])
                    if l.startswith('vllm:num_requests_waiting{'): w=float(l.split()[-1])
                s.mx=max(s.mx,int(r+w))
            except Exception: pass
            time.sleep(0.2)
    def end(s): s.stop=True; return s.mx
