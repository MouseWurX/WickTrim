"""llama.cpp's convert_hf_to_gguf.py with several processes writing the file, each on one thread.

  fast_convert.py [--writers N] LLAMA_CPP/convert_hf_to_gguf.py MODEL_DIR --outtype bf16 --outfile OUT.gguf

The converter itself is not changed: it decides every name, type and value. Only its last step differs. It writes the tensors one
after the other, and a mixture's expert matrices are each joined from a hundred small ones. On a rented computer that showed 252
processor threads the experts went at 40 MB/s, so a 63 GB file took 27 minutes, while the word table took 2 seconds for its 0.7 GB.
Here every tensor's place in the file is worked out first, and N processes fill in different tensors at the same time.
The file is the same, byte for byte (tests/test_large_runs.py checks it).

Linux and Mac (it uses fork). Each writer needs memory for one tensor opened up: about 8 GB for the largest of a 30B mixture.
"""

import os
import runpy
import sys
import time

# before numpy and PyTorch are loaded: the work is split by tensor, so more threads in each process only get in the way
for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"


def shares(sizes, n):
    """Split the tensors over n writers, the largest first, each to the writer with the least so far -> n lists of indexes."""
    out, load = [[] for _ in range(n)], [0] * n
    for i in sorted(range(len(sizes)), key=lambda i: -sizes[i]):
        w = load.index(min(load))
        out[w].append(i)
        load[w] += sizes[i]
    return out


def write_tensors(self, writers):
    """Takes the place of GGUFWriter.write_tensors_to_file."""
    self.write_ti_data_to_file()
    if len(self.fout) != 1 or self.temp_file is not None:
        sys.exit("fast_convert: only for one output file, without --use-temp-file")
    f = self.fout[0]
    self.write_padding(f, f.tell())
    f.flush()
    start = at = f.tell()
    jobs = []
    for name, ti in self.tensors[0].items():
        jobs.append((name, ti, at))
        at += self.ggml_pad(ti.nbytes, self.data_alignment)
    os.truncate(f.name, at)  # the gaps between tensors are zeros, as the converter writes them
    t0, pids = time.time(), []
    for mine in shares([ti.nbytes for _, ti, _ in jobs], writers):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                with open(f.name, "r+b") as out:
                    for i in sorted(mine):
                        name, ti, pos = jobs[i]
                        out.seek(pos)
                        ti.tensor.tofile(out)
                        if out.tell() - pos != ti.nbytes:
                            raise ValueError(f"{name}: wrote {out.tell() - pos} bytes, expected {ti.nbytes}")
                        ti.tensor = None
                        print(f"fast_convert: {name}, {time.time() - t0:.0f} s", flush=True)
                code = 0
            except BaseException as e:
                print(f"fast_convert: {type(e).__name__}: {e}", flush=True)
            finally:
                os._exit(code)
        pids.append(pid)
    if any([os.waitpid(p, 0)[1] for p in pids]):
        sys.exit("fast_convert: a writer stopped, so the file is not complete (if there is no reason above, it ran out of memory: use fewer --writers)")
    f.seek(at)
    print(f"fast_convert: {(at - start) / 1e9:.1f} GB in {time.time() - t0:.0f} s with {writers} writers", flush=True)


def main():
    args, writers = sys.argv[1:], 6
    if args[:1] == ["--writers"]:
        writers, args = max(1, int(args[1])), args[2:]
    if not args:
        sys.exit(__doc__)
    import gguf
    import torch

    torch.set_num_threads(1)
    gguf.GGUFWriter.write_tensors_to_file = lambda self, *, progress=False: write_tensors(self, writers)
    sys.argv = args
    sys.path.insert(0, os.path.dirname(os.path.abspath(args[0])))
    runpy.run_path(args[0], run_name="__main__")


if __name__ == "__main__":
    main()
