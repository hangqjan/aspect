#!/usr/bin/env python3
"""Exercise real signal cleanup of the monitor with disposable owned children."""
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

GUARD=Path(__file__).resolve().parents[2]/'m3b/memory/guarded_run.py'


class GuardInterruption(unittest.TestCase):
    def test_sigterm_and_sigint_stop_owned_descendants(self):
        for sig in (signal.SIGTERM,signal.SIGINT):
            with self.subTest(signal=sig),tempfile.TemporaryDirectory() as name:
                root=Path(name);child=root/'child.pid'
                driver=root/'driver.py'
                driver.write_text('import subprocess,sys,time\nfrom pathlib import Path\np=subprocess.Popen([sys.executable,"-c","import time;time.sleep(60)"])\nPath(sys.argv[1]).write_text(str(p.pid))\ntime.sleep(60)\n')
                process=subprocess.Popen([sys.executable,str(GUARD),'--output',str(root/'guard'),'--client-limit-mib','999999','--client-growth-mib','999999','--timeout','20','--',sys.executable,str(driver),str(child)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
                try:
                    deadline=time.monotonic()+10
                    while not child.exists() and time.monotonic()<deadline:time.sleep(.05)
                    self.assertTrue(child.exists())
                    pid=int(child.read_text());process.send_signal(sig)
                    output,_=process.communicate(timeout=10)
                    self.assertEqual(process.returncode,2,output)
                    summary=json.loads((root/'guard/summary.json').read_text())
                    self.assertEqual(summary['stop_reason'],'interrupted_by_signal_'+str(int(sig)))
                    deadline=time.monotonic()+3
                    while time.monotonic()<deadline:
                        state=subprocess.run(['ps','-p',str(pid),'-o','stat='],capture_output=True,text=True).stdout.strip()
                        if not state or state.startswith('Z'):break
                        time.sleep(.05)
                    self.assertTrue(not state or state.startswith('Z'),f'Owned child still running: {pid} {state}')
                finally:
                    if process.poll() is None:
                        process.send_signal(signal.SIGTERM);process.communicate(timeout=10)


    def test_ctest_adapter_forwards_interruption_to_monitor(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);pid_file=root/'aspect.pid'
            fake=root/'fake-aspect';fake.write_text('#!'+sys.executable+'\nimport os,time\nfrom pathlib import Path\nPath('+repr(str(pid_file))+').write_text(str(os.getpid()))\ntime.sleep(60)\n');fake.chmod(0o755)
            command=[sys.executable,str(Path(__file__).with_name('run_case.py')),'--case','contracts','--aspect',str(fake),'--output',str(root/'results'),'--timeout','20']
            for plugin in ('material','audit','native','quiet'):command+=['--'+plugin+'-plugin',sys.executable]
            process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            try:
                deadline=time.monotonic()+10
                while not pid_file.exists() and time.monotonic()<deadline:time.sleep(.05)
                self.assertTrue(pid_file.exists())
                process.send_signal(signal.SIGTERM);output,_=process.communicate(timeout=15)
                self.assertEqual(process.returncode,1,output)
                latest=json.loads((root/'results/contracts-latest.json').read_text())
                folder=Path(latest['folder']);self.assertEqual(latest['status'],'interrupted')
                guard=json.loads((folder/'guard/summary.json').read_text())
                self.assertEqual(guard['stop_reason'],'interrupted_by_signal_15')
                state=subprocess.run(['ps','-p',pid_file.read_text(),'-o','stat='],capture_output=True,text=True).stdout.strip()
                self.assertTrue(not state or state.startswith('Z'),state)
            finally:
                if process.poll() is None:process.send_signal(signal.SIGTERM);process.communicate(timeout=15)


    def test_missing_plugin_fails_before_launch_and_preserves_existing_data(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);marker=root/'launched';fake=root/'fake-aspect'
            fake.write_text('#!'+sys.executable+'\nfrom pathlib import Path\nPath('+repr(str(marker))+').write_text("unexpected launch")\n');fake.chmod(0o755)
            output=root/'results';output.mkdir();(output/'prior-evidence.txt').write_text('keep')
            command=[sys.executable,str(Path(__file__).with_name('run_case.py')),'--case','smoke','--aspect',str(fake),'--output',str(output)]
            for plugin in ('material','audit','native','quiet'):command+=['--'+plugin+'-plugin',str(root/'missing.so')]
            result=subprocess.run(command,capture_output=True,text=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('build compressible_adjoint_fixtures first',result.stderr)
            self.assertFalse(marker.exists())
            self.assertEqual((output/'prior-evidence.txt').read_text(),'keep')
            self.assertEqual(len(list(output.iterdir())),1)


if __name__=='__main__':unittest.main()
