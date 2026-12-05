#!/usr/bin/env python3
"""Bound our test process tree and observe desktop RSS; never kill the desktop app."""
import argparse,csv,json,os,signal,subprocess,time
from pathlib import Path

def processes():
 result={}
 for line in subprocess.check_output(['ps','-axo','pid,ppid,pgid,rss,comm'],text=True).splitlines()[1:]:
  p=line.strip().split(None,4)
  if len(p)==5:result[int(p[0])]=dict(ppid=int(p[1]),pgid=int(p[2]),rss=int(p[3])*1024,executable=p[4])
 return result

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--test-limit-mib',type=float,default=2048);p.add_argument('--client-limit-mib',type=float,default=2048);p.add_argument('--client-growth-mib',type=float,default=768);p.add_argument('--timeout',type=float,default=900);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
 command=a.command[1:] if a.command[:1]==['--'] else a.command
 if not command:p.error('command is required')
 a.output.mkdir(parents=True,exist_ok=True)
 (a.output/'summary.json').unlink(missing_ok=True)
 interruption=[None]
 def request_stop(signum,frame):interruption[0]=signum
 for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,request_stop)
 start=time.monotonic();peak_test=peak_client=0;reason=None;baseline=None
 with (a.output/'command.log').open('w') as log, (a.output/'memory.csv').open('w') as trace:
  writer=csv.DictWriter(trace,fieldnames=['seconds','test_tree_rss_bytes','client_rss_sum_bytes','client_processes']);writer.writeheader()
  proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  while True:
   table=processes();children={proc.pid}
   while True:
    old=len(children);children.update(pid for pid,x in table.items() if x['ppid'] in children)
    if len(children)==old:break
   client=[x for x in table.values() if x['executable'].startswith('/Applications/ChatGPT.app/Contents/')]
   test_rss=sum(table[pid]['rss'] for pid in children if pid in table);client_rss=sum(x['rss'] for x in client)
   if baseline is None:baseline=client_rss
   peak_test=max(peak_test,test_rss);peak_client=max(peak_client,client_rss)
   elapsed=time.monotonic()-start;writer.writerow(dict(seconds=elapsed,test_tree_rss_bytes=test_rss,client_rss_sum_bytes=client_rss,client_processes=len(client)));trace.flush()
   code=proc.poll()
   if code is not None:break
   if interruption[0] is not None:reason='interrupted_by_signal_'+str(interruption[0])
   elif test_rss>a.test_limit_mib*1024**2:reason='test_tree_memory_limit'
   elif client_rss>a.client_limit_mib*1024**2:reason='client_memory_limit'
   elif client_rss-baseline>a.client_growth_mib*1024**2:reason='client_memory_growth_limit'
   elif elapsed>a.timeout:reason='timeout'
   if reason:
    # Freeze the owning driver first: it must not start another detached case.
    try:os.kill(proc.pid,signal.SIGSTOP)
    except ProcessLookupError:pass
    for pgid in {table[pid]['pgid'] for pid in children if pid in table}:
     try:os.killpg(pgid,signal.SIGTERM)
     except ProcessLookupError:pass
    try:os.kill(proc.pid,signal.SIGCONT)
    except ProcessLookupError:pass
    try:proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
     for pid in children:
      try:os.kill(pid,signal.SIGKILL)
      except ProcessLookupError:pass
     proc.wait(timeout=5)
    code=proc.returncode;break
   time.sleep(.5)
 summary=dict(command=command,returncode=code,stop_reason=reason,elapsed_seconds=elapsed,peak_test_tree_rss_mib=peak_test/1024**2,peak_client_rss_sum_mib=peak_client/1024**2,client_start_rss_sum_mib=baseline/1024**2,client_end_rss_sum_mib=client_rss/1024**2,
  note='RSS sums conservatively double-count shared pages. Client process identification is executable path, not ancestry. VSZ is not used. Only this test tree is terminated on a limit.')
 (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
 if reason or code:raise SystemExit(2)
if __name__=='__main__':main()
