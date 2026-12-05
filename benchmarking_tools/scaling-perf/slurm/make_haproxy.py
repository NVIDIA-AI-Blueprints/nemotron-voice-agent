"""Write haproxy-multi.cfg: ASR/TTS backends on node A (given IP), LLM and app replicas on this node."""
import sys
a = sys.argv[1]; n_asr = int(sys.argv[2]); n_tts = int(sys.argv[3]); n_llm = int(sys.argv[4]); n_app = int(sys.argv[5])
cfg = """global
  maxconn 16384

defaults
  mode tcp
  timeout connect 5s
  timeout client 600s
  timeout server 600s
  timeout check 3s

frontend asr_grpc
  bind :50152
  default_backend asr_grpc
backend asr_grpc
  balance leastconn
  option httpchk GET /v1/health/ready
"""
for k in range(n_asr):
    cfg += f"  server a{k+1} {a}:{50162+100*k} check port {9161+100*k} inter 3s\n"
cfg += "\nfrontend asr_http\n  bind :9001\n  default_backend asr_http\nbackend asr_http\n  balance roundrobin\n  option httpchk GET /v1/health/ready\n"
for k in range(n_asr):
    cfg += f"  server a{k+1} {a}:{9161+100*k} check inter 3s\n"
cfg += "\nfrontend tts\n  bind :9700\n  default_backend tts\nbackend tts\n  balance leastconn\n  option httpchk GET /v1/health/ready\n"
import os
backends = os.environ['TTS_BACKENDS'].split(',') if os.environ.get('TTS_BACKENDS') else [f'{a}:{9301+100*k}' for k in range(n_tts)]
for k, b in enumerate(backends):
    cfg += f'  server t{k+1} {b} check inter 3s\n'
cfg += "\nfrontend llm\n  mode http\n  bind :18000\n  default_backend llm\nbackend llm\n  mode http\n  balance leastconn\n  option httpchk GET /v1/health/ready\n"
for k in range(n_llm):
    cfg += f"  server l{k+1} 127.0.0.1:{18101+100*k} check inter 3s\n"
cfg += "\nfrontend app\n  bind :7860\n  default_backend app\nbackend app\n  balance leastconn\n"
for i in range(1, n_app + 1):
    cfg += f"  server r{i:02d} 127.0.0.1:{7900+i} check inter 4s\n"
open("haproxy-multi.cfg", "w").write(cfg)
