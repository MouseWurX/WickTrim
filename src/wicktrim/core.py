"""Where the method's scripts are, and how to run one."""
import json
import os
import signal
import subprocess
import sys
import threading

FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts")
# every script the program runs, and what those import
SCRIPTS = ("bits_pick.py", "cores.py", "gguf_mix.py", "hess_hf.py", "imatrix_gaps.py", "iq_round.py", "part_read.py", "part_sweep.cpp", "part_sweep.py", "plain_plan.py", "plan_gate.py", "side_by_side.py", "wick_mask.py", "words.py")


def folder():
    gone = [s for s in SCRIPTS if not os.path.isfile(os.path.join(FOLDER, s))]
    if gone:
        raise SystemExit(f"wicktrim: its script {gone[0]} is missing. Install WickTrim again (see the README).")
    return FOLDER


def script(name):
    return os.path.join(folder(), SCRIPTS[SCRIPTS.index(name)])


class StepFailed(SystemExit):
    pass


_child = None      # the command that is running, so that a stop reaches it
_starting = threading.RLock()   # held while a command starts: a stop from the window's thread in that moment waits, and doesn't miss it
_stopping = False  # the window asked for a stop: a command that ends now didn't fail, it was ended


def stop_child():
    """end the running command and everything it started"""
    with _starting:
        p = _child
    if p is None or p.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def start(cmd, **kw):
    """Popen in a group of its own (see stop_child)"""
    global _child
    with _starting:
        _child = subprocess.Popen([str(c) for c in cmd], **({} if os.name == "nt" else {"start_new_session": True}), **kw)
    return _child


def wait(p, look=None):
    """look: called every few seconds while the command runs"""
    try:
        while True:
            try:
                rc = p.wait(5 if look else None)
                break
            except subprocess.TimeoutExpired:
                look()
        if _stopping:
            os._exit(130)
        return rc
    except BaseException:   # Ctrl+C
        stop_child()
        raise


def stop_on_signals():
    """the commands run in groups of their own, so a kill or a closed terminal has to be passed on to them"""
    def end(n, _):
        stop_child()
        os._exit(128 + n)
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name) and signal.getsignal(getattr(signal, name)) != signal.SIG_IGN:   # nohup stays nohup
            signal.signal(getattr(signal, name), end)


def stop_with_parent():
    """for a window that runs this program: when it closes our input, or is gone, stop"""
    def watch():
        global _stopping
        try:
            while sys.stdin.buffer.read(1024):
                pass
        except (OSError, ValueError):
            pass
        _stopping = True
        stop_child()
        os._exit(130)
    threading.Thread(target=watch, daemon=True).start()


def tell(**what):
    """one line for a window to read"""
    print(json.dumps(what), flush=True)


def run(cmd, log, env=None, ok=(0,), look=None):
    """run a command with its output in a log file; stop with the log's last lines when it fails. Returns the exit code"""
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w", encoding="utf-8", errors="replace") as f:
        f.write("$ " + " ".join(map(str, cmd)) + "\n"); f.flush()
        rc = wait(start(cmd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}), look)
    if rc not in ok:
        with open(log, encoding="utf-8", errors="replace") as f:
            tail = "".join(f.readlines()[-12:])
        raise StepFailed(f"wicktrim: {os.path.basename(str(cmd[1] if str(cmd[0]) == sys.executable else cmd[0]))} stopped "
                         f"(exit {rc}). Its last lines:\n{tail}\nFull log: {log}")
    return rc


def python(name, args, log, env=None, ok=(0,)):
    return run([sys.executable, script(name), *args], log, env, ok)
